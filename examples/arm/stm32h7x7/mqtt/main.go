//go:build baremetal

// Example: Zero-allocation MQTT 5.0 client on STM32H747 (e.g. Arduino GIGA R1 WiFi)
//
// Demonstrates:
//   - Generic monomorphization over concrete *net.TCPConn and *mqtt.MemoryStorage
//     (eliminating net.Conn and Storage interface calls)
//   - Static .bss buffers and in-place Init() for zero runtime heap allocations
//   - Zero-allocation JSON telemetry encoding and command decoding via
//     encoding/json (json.Warmup, json.MarshalAppend, json.UnmarshalPtr)
//   - Persistent MQTT 5.0 sessions (CleanStart: false, SessionExpiryInterval)
//     with automatic QoS 1/2 transaction replay across reconnects via SetConn
//   - Last Will and Testament (WillDelayInterval, retained offline status)
//   - Zero-copy command handling via SubscribeTopic + MessageHandler, including
//     MQTT 5.0 Request/Response (ResponseTopic + CorrelationData)
//   - Bandwidth-saving MQTT 5.0 Topic Alias telemetry publishing
//
// Build (from examples/):
//
//	sigoc build --cpu stm32h747xi -Os ./arm/stm32h7x7/mqtt
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/mqtt"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/uart"
)

const (
	clientID       = "giga-r1-01"
	statusTopic    = "devices/giga-r1-01/status"
	telemetryTopic = "devices/giga-r1-01/telemetry"
	commandFilter  = "devices/giga-r1-01/cmd/+"

	telemetryAlias uint16 = 1
	statusLED             = pin.PJ13
)

type telemetryMessage struct {
	Seq uint32 `json:"seq"`
	LED bool   `json:"led"`
}

type statusMessage struct {
	Online bool `json:"online"`
}

type ledAction uint8

const (
	ledActionNone ledAction = iota
	ledActionOn
	ledActionOff
	ledActionToggle
)

func (a *ledAction) UnmarshalText(text []byte) error {
	switch {
	case bytes.EqualFold(text, []byte("on")):
		*a = ledActionOn
	case bytes.EqualFold(text, []byte("off")):
		*a = ledActionOff
	case bytes.EqualFold(text, []byte("toggle")):
		*a = ledActionToggle
	default:
		return errors.New("unknown LED action")
	}
	return nil
}

type ledCommand struct {
	Action ledAction `json:"action"`
	LED    bool      `json:"led"`
}

type commandAck struct {
	OK  bool `json:"ok"`
	LED bool `json:"led"`
}

var (
	console = uart.UART1

	brokerAddr = net.TCPAddr{
		IP:   [4]byte{192, 168, 1, 10},
		Port: 1883,
	}

	// Static .bss packet and persistence buffers (0 runtime heap allocations).
	rxBuf          [1536]byte
	txBuf          [1536]byte
	storageEntries [8]mqtt.StorageEntry
	storageArena   [2048]byte
	storageInbound [8]uint16

	sessionStore mqtt.MemoryStorage
	mqttClient   mqtt.Client[*net.TCPConn, *mqtt.MemoryStorage]

	telemetryPayload [96]byte
	willPayloadBuf   [32]byte
	onlinePayloadBuf [32]byte
	ackPayloadBuf    [48]byte
)

func main() {
	hal.ConfigureClocks()

	statusLED.SetMode(pin.Output)
	statusLED.High() // Active-low LED off initially

	console.Configure(uart.Config{
		Enable:          true,
		TX:              pin.PA9,
		RX:              pin.PB7,
		Baud:            115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	})
	console.WriteString("MQTT 5.0 telemetry node starting\r\n")

	// Pre-warm JSON codecs once at startup for zero steady-state allocations.
	json.Warmup[telemetryMessage]()
	json.Warmup[statusMessage]()
	json.Warmup[ledCommand]()
	json.Warmup[commandAck]()

	// Register your board's Wi-Fi / Ethernet net.Device and start net.Poll()
	// prior to dialing TCP:
	//   net.RegisterDevice(wifiDev, net.StaticIPv4(...))
	//   go net.Poll()

	sessionStore.Init(storageEntries[:], storageArena[:], storageInbound[:])
	mqttClient.Init(nil, &sessionStore, mqtt.Config{
		RxBuffer:     rxBuf[:],
		TxBuffer:     txBuf[:],
		ReadTimeout:  5 * time.Second,
		WriteTimeout: 5 * time.Second,
		PollTimeout:  25 * time.Millisecond,
	})

	runSessionLoop()
}

func runSessionLoop() {
	ctx := context.Background()
	dialer := net.Dialer{Timeout: 10 * time.Second}
	var seq uint32

	offlineMsg := statusMessage{Online: false}
	willPayload, _ := json.MarshalAppend(willPayloadBuf[:0], &offlineMsg)

	onlineMsg := statusMessage{Online: true}
	onlinePayload, _ := json.MarshalAppend(onlinePayloadBuf[:0], &onlineMsg)

	for {
		conn, err := dialer.DialTCP("tcp4", nil, &brokerAddr)
		if err != nil {
			console.WriteString("TCP dial failed: " + err.Error() + "\r\n")
			time.Sleep(3 * time.Second)
			continue
		}

		if err := mqttClient.SetConn(conn); err != nil {
			_ = conn.Close()
			time.Sleep(time.Second)
			continue
		}

		err = mqttClient.Connect(ctx, &mqtt.Connect{
			Version:               mqtt.MQTT5,
			ClientID:              clientID,
			CleanStart:            false,
			SessionExpiryInterval: 300,
			KeepAlive:             30,
			TopicAliasMaximum:     4,
			WillFlag:              true,
			WillQoS:               mqtt.QoS1,
			WillRetain:            true,
			WillDelayInterval:     10,
			WillTopic:             statusTopic,
			WillPayload:           willPayload,
		})
		if err != nil {
			console.WriteString("MQTT connect failed: " + err.Error() + "\r\n")
			_ = conn.Close()
			time.Sleep(3 * time.Second)
			continue
		}
		console.WriteString("MQTT connected\r\n")

		// Run Poll on a dedicated goroutine so SUBACK / PUBACK / PUBREC / PINGRESP
		// and incoming commands are processed concurrently.
		pollErrCh := make(chan error, 1)
		go pollWorker(pollErrCh)

		// Re-subscribe when the broker did not resume an existing session.
		if !mqttClient.SessionPresent() {
			if _, err := mqttClient.SubscribeTopic(ctx, commandFilter, mqtt.QoS1, onCommand); err != nil {
				console.WriteString("MQTT subscribe failed: " + err.Error() + "\r\n")
				_ = mqttClient.Disconnect(ctx, false)
				<-pollErrCh
				time.Sleep(2 * time.Second)
				continue
			}
		}

		// Publish retained JSON birth status.
		_, _ = mqttClient.PublishBytes(ctx, statusTopic, onlinePayload, mqtt.QoS1, true)

		aliasEstablished := false
		sessionActive := true
		for sessionActive {
			select {
			case perr := <-pollErrCh:
				console.WriteString("MQTT poll ended: " + perr.Error() + "\r\n")
				sessionActive = false
			default:
				seq++
				telem := telemetryMessage{
					Seq: seq,
					LED: !statusLED.Get(),
				}
				payload, err := json.MarshalAppend(telemetryPayload[:0], &telem)
				if err != nil {
					console.WriteString("JSON marshal error: " + err.Error() + "\r\n")
					time.Sleep(5 * time.Second)
					continue
				}

				// Establish TopicAlias=1 on the first publish of this TCP connection;
				// omit the topic string on subsequent publishes to save wire bytes.
				topic := ""
				if !aliasEstablished {
					topic = telemetryTopic
				}
				_, err = mqttClient.Publish(ctx, mqtt.Publish{
					Topic:      topic,
					TopicAlias: telemetryAlias,
					Payload:    payload,
					QoS:        mqtt.QoS1,
				})
				if err != nil {
					if err == mqtt.ErrTopicAliasInvalid {
						// Broker advertised TopicAliasMaximum == 0; send full topic.
						_, err = mqttClient.PublishBytes(ctx, telemetryTopic, payload, mqtt.QoS1, false)
					}
					if err != nil {
						console.WriteString("MQTT publish error: " + err.Error() + "\r\n")
					}
				} else {
					aliasEstablished = true
				}
				time.Sleep(5 * time.Second)
			}
		}

		time.Sleep(2 * time.Second)
	}
}

func pollWorker(errCh chan<- error) {
	for {
		if err := mqttClient.PollTimeout(25 * time.Millisecond); err != nil {
			errCh <- err
			return
		}
	}
}

// onCommand runs synchronously inside Poll with a zero-copy view into rxBuf.
func onCommand(msg *mqtt.Message) {
	ok := false
	if bytes.HasSuffix(msg.TopicBytes, []byte("/led")) {
		var cmd ledCommand
		if err := json.UnmarshalPtr(msg.Payload, &cmd); err == nil {
			ok = true
			switch cmd.Action {
			case ledActionOn:
				statusLED.Low()
			case ledActionOff:
				statusLED.High()
			case ledActionToggle:
				statusLED.Toggle()
			default:
				statusLED.Set(!cmd.LED)
			}
		} else {
			var act ledAction
			if err := act.UnmarshalText(bytes.TrimSpace(msg.Payload)); err == nil {
				ok = true
				switch act {
				case ledActionOn:
					statusLED.Low()
				case ledActionOff:
					statusLED.High()
				case ledActionToggle:
					statusLED.Toggle()
				}
			}
		}
	}

	// MQTT 5.0 Request/Response: reply with JSON status if ResponseTopic is set.
	if len(msg.ResponseTopic) > 0 {
		ack := commandAck{
			OK:  ok,
			LED: !statusLED.Get(),
		}
		if payload, err := json.MarshalAppend(ackPayloadBuf[:0], &ack); err == nil {
			_, _ = mqttClient.Publish(context.Background(), mqtt.Publish{
				Topic:           string(msg.ResponseTopic),
				Payload:         payload,
				QoS:             mqtt.QoS0,
				CorrelationData: msg.CorrelationData,
			})
		}
	}
}
