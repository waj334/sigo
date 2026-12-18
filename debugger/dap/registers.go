package dap

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"time"
)

// The proxy's own requests for an IDE's peripheral register view:
//
//   - sigo/peripherals: the target chip's peripherals, registers and fields,
//     as 'sigoc ide peripherals' prints them.
//   - sigo/readRegisters {registers: [{address, size}]}: each register's
//     value, read on its own at its width in bits, so no read touches a
//     neighbor (a FIFO or a read-to-clear status register). The response
//     has {values: [{address, value} or {address, error}]}, in order.
//   - sigo/writeRegister {address, size, value}: writes one register.
//
// Values are numbers: registers are at most 64 bits wide, and the targets
// are little-endian.

type registerRef struct {
	Address uint64 `json:"address"`
	// Size is the register's width in bits: 8, 16, 32 or 64.
	Size int `json:"size"`
}

type registerValue struct {
	Address uint64  `json:"address"`
	Value   *uint64 `json:"value,omitempty"`
	Error   string  `json:"error,omitempty"`
}

// registerTimeout bounds each register access.
const registerTimeout = 5 * time.Second

// handleRegisterRequest serves the sigo/ register requests; it reports
// whether m was one.
func (p *Proxy) handleRegisterRequest(m *Message) bool {
	switch m.Command {
	case "sigo/peripherals":
		var fetch func() (any, error)
		if p.backend != nil {
			fetch = p.backend.Peripherals
		}
		go func() {
			if fetch == nil {
				p.respond(m, false, "this session has no peripheral definitions", nil)
				return
			}
			periphs, err := fetch()
			if err != nil {
				p.respond(m, false, err.Error(), nil)
				return
			}
			p.respond(m, true, "", periphs)
		}()
		return true
	case "sigo/readRegisters":
		var args struct {
			Registers []registerRef `json:"registers"`
		}
		if err := json.Unmarshal(m.Arguments, &args); err != nil {
			p.respond(m, false, "bad sigo/readRegisters arguments: "+err.Error(), nil)
			return true
		}
		go func() {
			values := make([]registerValue, 0, len(args.Registers))
			for _, r := range args.Registers {
				v := registerValue{Address: r.Address}
				if value, err := p.readRegister(r); err != nil {
					v.Error = err.Error()
				} else {
					v.Value = &value
				}
				values = append(values, v)
			}
			p.respond(m, true, "", map[string]any{"values": values})
		}()
		return true
	case "sigo/writeRegister":
		var args struct {
			registerRef
			Value uint64 `json:"value"`
		}
		if err := json.Unmarshal(m.Arguments, &args); err != nil {
			p.respond(m, false, "bad sigo/writeRegister arguments: "+err.Error(), nil)
			return true
		}
		go func() {
			if err := p.writeRegister(args.registerRef, args.Value); err != nil {
				p.respond(m, false, err.Error(), nil)
				return
			}
			p.respond(m, true, "", nil)
		}()
		return true
	}
	return false
}

func registerBytes(r registerRef) (int, error) {
	switch r.Size {
	case 8, 16, 32, 64:
		return r.Size / 8, nil
	}
	return 0, fmt.Errorf("register at %#x: unsupported size %d", r.Address, r.Size)
}

func (p *Proxy) readRegister(r registerRef) (uint64, error) {
	n, err := registerBytes(r)
	if err != nil {
		return 0, err
	}
	args, _ := json.Marshal(map[string]any{"memoryReference": fmt.Sprintf("%#x", r.Address), "count": n})
	resp := p.call("readMemory", args, registerTimeout)
	if resp == nil || resp.Success == nil || !*resp.Success {
		return 0, fmt.Errorf("reading %#x: %s", r.Address, messageOf(resp))
	}
	var body struct {
		Data string `json:"data"`
	}
	_ = json.Unmarshal(resp.Body, &body)
	data, err := base64.StdEncoding.DecodeString(body.Data)
	if err != nil || len(data) != n {
		return 0, fmt.Errorf("reading %#x: got %d of %d bytes", r.Address, len(data), n)
	}
	var buf [8]byte
	copy(buf[:], data)
	return binary.LittleEndian.Uint64(buf[:]), nil
}

func (p *Proxy) writeRegister(r registerRef, value uint64) error {
	n, err := registerBytes(r)
	if err != nil {
		return err
	}
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], value)
	args, _ := json.Marshal(map[string]any{
		"memoryReference": fmt.Sprintf("%#x", r.Address),
		"data":            base64.StdEncoding.EncodeToString(buf[:n]),
	})
	resp := p.call("writeMemory", args, registerTimeout)
	if resp == nil || resp.Success == nil || !*resp.Success {
		return fmt.Errorf("writing %#x: %s", r.Address, messageOf(resp))
	}
	return nil
}
