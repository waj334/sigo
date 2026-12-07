//go:build baremetal && enable_tls

// Example: HTTPS client on STM32H747 (e.g. Arduino GIGA R1 WiFi)
//
// Demonstrates:
//   - Embedded Root CA verification via //go:embed and crypto/x509.CertPool
//   - Hardware TRNG entropy seeding via tls.SetEntropySource (STM32H7 RNG)
//   - Optional external crypto element (ATECC608A) CertStore, Signer, and
//     CryptoProvider hook registration (see atecc608a_stub.go)
//   - HTTPS GET and POST using net/http with TLS connection pooling and
//     TLS session resumption (ClientSessionCache)
//   - Direct tls.DialWithDialer and SetReadDeadline BIO timeout handling
//   - Dedicated //sigo:stacksize 8192 worker goroutine for TLS handshakes
//
// Build (from a module requiring pkg.si-go.dev/chip):
//
//	sigoc build --cpu stm32h747xi --tags enable_tls -O s .
package main

import (
	"crypto/tls"
	"crypto/x509"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/rng"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/uart"
)

//go:embed root_ca.pem
var rootCAPEM []byte

func init() {
	hal.ConfigureClocks()

	uart.USART1.Configure(uart.Config{
		Enable:          true,
		TX:              pin.PA9,
		RX:              pin.PB7,
		Baud:            115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	})

	os.Stdin = uart.USART1
	os.Stdout = uart.USART1
	os.Stderr = uart.USART1
}

func main() {
	// 1. Initialize hardware TRNG and register it as the TLS entropy source.
	//    Without SetEntropySource, crypto/tls fails closed with ErrNoEntropySource.
	rng.RNG.Init()
	tls.SetEntropySource(readHardwareEntropy)

	// 2. Optional: register a wall-clock Unix timestamp source (e.g. RTC/SNTP)
	//    for X.509 NotBefore/NotAfter validation. If unavailable, set
	//    SkipTimeVerify: true on tls.Config instead.
	tls.SetTimeSource(func() int64 {
		// Replace with RTC / SNTP epoch seconds on target hardware.
		return 1795910400 // 2026-11-29T00:00:00Z
	})

	// 3. Optional: attach an external crypto element (such as the ATECC608A
	//    on Arduino GIGA R1) for offloaded P-256 verification/ECDH and
	//    hardware-resident mTLS keys & certificates.
	//
	//    se := newATECC608AElement(/* i2cBus */)
	//    tls.SetCryptoProvider(se.CryptoProvider())
	var certStore tls.CertStore // set to `se` when hardware element is wired

	// 4. Select a network backend (e.g. `import _ "net/backend/lwip/bind"`) and
	//    register your board's Ethernet/Wi-Fi device.NetDevice (lwIP polling
	//    starts automatically).
	//    Example:
	//      lwip.RegisterNetDevice(wifiDev)

	// Run TLS/HTTPS requests on a goroutine with an 8 KiB stack.
	done := make(chan struct{})
	go httpsWorker(certStore, done)
	<-done

	for {
		time.Sleep(time.Second)
	}
}

// readHardwareEntropy fills dst from the STM32H747 on-chip hardware TRNG.
// On boards with an ATECC608A, this may alternatively call ATECC608A RANDOM
// (or XOR both sources together).
func readHardwareEntropy(dst []byte) error {
	for i := 0; i < len(dst); {
		word := rng.RNG.Uint64()
		if word == 0 {
			// Guard against seed error recovery returning 0; retry once.
			word = rng.RNG.Uint64()
			if word == 0 {
				return errors.New("rng: hardware entropy unavailable")
			}
		}
		for shift := uint(0); shift < 32 && i < len(dst); shift += 8 {
			dst[i] = byte(word >> shift)
			i++
		}
	}
	return nil
}

//sigo:stacksize 8192
func httpsWorker(certStore tls.CertStore, done chan<- struct{}) {
	defer func() {
		close(done)
	}()

	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(rootCAPEM) {
		fmt.Println("failed to load embedded root CA")
		return
	}

	tlsCfg := &tls.Config{
		RootCAs:      roots,
		CertStore:    certStore,
		NextProtos:   []string{"http/1.1"},
		MinVersion:   tls.VersionTLS12,
		MaxVersion:   tls.VersionTLS13,
		SessionCache: tls.NewLRUClientSessionCache(4),
	}
	defer tlsCfg.Close()

	client := &http.Client{
		TLSConfig:       tlsCfg,
		MaxIdleTLSConns: 1, // bound retained TLS record buffer SRAM
	}
	defer client.CloseIdleConnections()

	// Example 1: HTTPS GET using connection pooling (scheme=1).
	fmt.Println("GET https://example.com/status")
	if resp, err := client.GetURL("https://example.com/status"); err != nil {
		fmt.Println("GET failed:", err)
	} else {
		var bodyBuf [256]byte
		for {
			n, rerr := resp.Body.Read(bodyBuf[:])
			if n > 0 {
				_, _ = os.Stdout.Write(bodyBuf[:n])
			}
			if rerr == io.EOF || rerr != nil {
				break
			}
		}
		_ = resp.Body.Close()
	}

	// Example 2: HTTPS POST reusing the pooled TLS connection or session ticket.
	payload := []byte(`{"device":"giga-r1","status":"online"}`)
	if resp, err := client.PostBytesURL("https://example.com/telemetry", "application/json", payload); err != nil {
		fmt.Println("POST failed:", err)
	} else {
		_ = resp.Body.Close()
	}

	// Example 3: Direct tls.DialWithDialer with handshake + read deadlines.
	dialer := &net.Dialer{Timeout: 10 * time.Second}
	conn, err := tls.DialWithDialer(dialer, "tcp", "example.com:443", tlsCfg)
	if err != nil {
		fmt.Println("TLS dial failed:", err)
		return
	}
	defer conn.Close()

	_ = conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	var peek [64]byte
	if _, rerr := conn.Read(peek[:]); errors.Is(rerr, os.ErrDeadlineExceeded) {
		// Timeout leaves the TLS session intact; refresh deadline to continue.
		_ = conn.SetReadDeadline(time.Time{})
	}
}
