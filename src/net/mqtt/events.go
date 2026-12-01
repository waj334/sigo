package mqtt

import (
	"context"
	"errors"
	"io"
	"math/rand"
	"time"
)

// Event represents a control packet notification delivered over an EventChannel
// by value (avoiding per-event heap allocation and interface boxing).
type Event struct {
	PacketType     PacketType
	ReasonCode     ReasonCode
	PacketID       uint16
	SessionPresent bool

	// Publish is populated when PacketType == PacketPublish on EventChannels.
	Publish Publish
}

// EventChannel receives value-based Event notifications from Client.
type EventChannel struct {
	C    <-chan Event
	Done <-chan struct{}

	id      uint16
	channel chan Event
	done    chan struct{}
}

// MessageHandler is invoked synchronously during Poll with a zero-copy Message
// view into the receive buffer.
type MessageHandler func(msg *Message)

// AuthHandler handles enhanced authentication challenges (AUTH 0x18) during
// Connect or re-authentication. Given the server's AUTH packet, it returns the
// client's response AuthenticationData (and optional ReasonCode, defaulting to
// ReasonContinueAuthentication).
type AuthHandler func(auth *Auth) (authData []byte, err error)

// Backoff retries fn with exponential jittered backoff while fn returns io.EOF
// until fn succeeds, returns a non-EOF error, or ctx is canceled.
func Backoff(ctx context.Context, fn func() error) error {
	shift := uint(0)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := fn()
		if err == nil {
			return nil
		}
		if !errors.Is(err, io.EOF) {
			return err
		}
		baseMs := int64(10) << min(shift, 12)
		if shift < 12 {
			shift++
		}
		delay := time.Duration(int64(rand.Uint32()%1000)+baseMs) * time.Millisecond
		deadline := time.Now().Add(delay)
		for time.Now().Before(deadline) {
			if err := ctx.Err(); err != nil {
				return err
			}
			rem := time.Until(deadline)
			if rem > 25*time.Millisecond {
				rem = 25 * time.Millisecond
			}
			if rem > 0 {
				time.Sleep(rem)
			}
		}
	}
}
