# Network Stack Split Plan

The `net` package is split so that firmware links only the network stack it
uses. lwIP becomes one backend among others, and a network device with its own
IP stack (the WINC1500) can replace it. A device that does TLS on-chip can
also replace mbedTLS. Backends are chosen at link time through weak symbols,
so the program never pays for interface dispatch on a socket or TLS call.

This file is the plan as of 2026-12-07.

## Why

`net` is one cgo package that calls `lwip_init()` from `init`. Any import of
`net` therefore links all of lwIP, including its 16 KiB heap and 24 KiB pbuf
pool. The WINC1500 driver imports `net` only for the `RxFrame` and `NetDevice`
types. As a result, a WINC test for the Adafruit Feather M0 WiFi (SAMD21, 32 KiB
RAM, 256 KiB flash) needs about 59 KiB of RAM and does not link. The GIGA R1's
Cortex-M4 image, which runs the Wi-Fi driver behind `wlanipc`, also links lwIP
without using it.

Today `net` mixes three things:

1. Driver types: `RxFrame` and `NetDevice`.
2. The user API: `Dial`, `Dialer`, `Conn`, `TCPConn`, `UDPConn`, addresses, the
   resolver and deadline handling. `crypto/tls`, `net/http`, `net/mqtt`,
   `net/sntp` and applications use it.
3. The lwIP stack: `lwip.go`, `netif.go`, `sys_arch.go`, `RegisterNetDevice`,
   `Poll`, and the lwIP calls inside `tcp.go` and `udp.go`.

## Packages after the split

| Package | Contents | cgo |
| --- | --- | --- |
| `net/device` | `RxFrame` (with `Release`) and `NetDevice`: the types drivers implement | No |
| `net` | User API: `Dial`, `Dialer`, `Listen`, `Conn`, `TCPConn`, `UDPConn`, addresses, resolver, deadlines. Declares the weak backend entry points | No |
| `net/backend/lwip` | The lwIP code moved out of `net`: `RegisterNetDevice`, `Poll`, `NetInterface`, and the lwIP side of TCP and UDP as plain functions (`lwip.TCPDial`, ...) | Yes |
| `net/backend/lwip/bind` | Strong `net.stack*` definitions forwarding to `net/backend/lwip`; imported for side effects | No |
| `net/backend/mux` | Strong `net.stack*` definitions that route between two backends by a handle bit (phase 7) | No |
| `crypto/tls` | Declares the weak TLS entry points. mbedTLS (`enable_tls`) or `ErrTLSDisabled` stubs are the defaults | Yes, with `enable_tls` |
| `drivers/microchip/winc` | WINC socket methods for `ModeNormal` | No |
| `drivers/microchip/winc/tls` | Strong TLS entry points backed by WINC TLS sockets; takes effect only when imported for side effects | No |

## Link-time binding

A package declares each backend entry point as a weak default, in the same way
`time` already declares `runtime.nextsleep`:

```go
//sigo:export net.stackTCPDial
//sigo:linkage weak
func stackTCPDial(raddr, laddr *TCPAddr, deadline time.Time) (h uint32, local TCPAddr, err error) {
	return 0, TCPAddr{}, ErrNoStack
}
```

A backend provides a strong `//sigo:export` definition with the same name.

- Calls are direct. The linker resolves them to the strong definition, so a
  connect or a `Read`/`Write` involves no interface or function-pointer call.
- Connections are opaque `uint32` handles that only the backend interprets,
  such as a WINC socket number or an lwIP connection slot. `TCPConn`, `UDPConn`
  and `tls.Conn` stay concrete types that hold a handle.
- With no backend, the weak defaults return `ErrNoStack` and pull nothing else
  in.
- If two backends are linked, two strong definitions of one symbol fail the
  link. That enforces one backend per image.
- Overridden defaults are dropped by `--gc-sections`, so their dependencies are
  not linked either. For example, a WINC image built with `enable_tls` carries
  no mbedTLS once `winc/tls` is imported.

Generic drivers cannot export symbols, because Go cannot export a generic
function. Their strong definitions therefore live where the concrete driver
type is known: in the board package, or in the application if there is no
board. They are short forwarding functions that the compiler can inline, for
example:

```go
//sigo:export net.stackTCPDial
func stackTCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	return WiFi.SocketDial(raddr, laddr, deadline)
}
```

Each backend keeps its implementation separate from its binding. The
implementation is plain Go functions or driver methods; the binding is a small
package, imported for side effects, that exports the strong `net.stack*`
symbols and forwards to them. A firmware imports exactly one binding. To use
two backends in one image, it imports `net/backend/mux` instead (phase 7),
which calls each backend directly and picks one by a bit in the handle.

## Overview

| Phase | Scope | Exit criteria |
| --- | --- | --- |
| 1 | `net/device` package; drivers switch to it | verify.sh, GIGA build; Feather WINC Ethernet-mode build fits |
| 2 | `net` without lwIP: weak `net.stack*` entry points and handle-based connections | Host test backend passes; mqtt/sntp/http host tests pass |
| 3 | `net/backend/lwip` provides the strong `net.stack*` definitions | GIGA and esp32c3 Wi-Fi builds; size comparison |
| 4 | Weak `tls.impl*` entry points; mbedTLS reworked to handles | `enable_tls` host test; defaults show as `W` |
| 5 | WINC sockets, board binding, `winc/tls` | Feather builds with and without `winc/tls` |
| 6 | Hardware validation | TCP/UDP echo between Feather and Plasma 2350 W; TLS GET from the Feather |
| 7 | `net/backend/mux`: two backends in one image | Host tests with two fake backends; link and disassembly checks. Hardware test deferred: no two-network board available |

Every phase ends with verify.sh passing. The phases run in order.

## Phase 1: `net/device`

- Move `RxFrame` (with `Release`) and `NetDevice` into `net/device`.
- `net` keeps `type RxFrame = device.RxFrame` and
  `type NetDevice = device.NetDevice`, so existing code still compiles.
- Switch the WINC, CYW4343W, ESP32 Wi-Fi and GIGA `wlanipc` drivers to import
  `net/device`.
- Check: verify.sh, the GIGA R1 build, and a Feather WINC build in Ethernet
  mode that now fits. The GIGA's Cortex-M4 image no longer links lwIP.

## Phase 2: `net` without lwIP

- New `net/stack.go` declares the weak entry points:
  - TCP: `stackTCPDial`, `stackTCPListen`, `stackTCPAccept`, `stackTCPRead`,
    `stackTCPWrite`, `stackTCPClose`.
  - UDP: `stackUDPOpen`, `stackUDPReadFrom`, `stackUDPWriteTo`,
    `stackUDPClose`.
  - Other: `stackLookupIPv4`, `stackEnsureStartPoll`, `stackWake`.
  - `net` invokes `stackEnsureStartPoll` automatically before opening sockets or
    resolving hostnames so backends with a background poller start idempotently
    without requiring manual `go Poll()` calls in firmware.
- Blocking reads, writes and accepts take a deadline and return
  `errWouldBlock` when they cannot finish. `net` then waits on a channel shared
  by all connections. The backend signals it by calling `net.notify()`, an
  exported symbol drivers call directly. It wakes every waiter, which then
  retries, so it takes no handle and works unchanged behind the mux.
- Handles must stay below `1 << 31`; the mux uses the top bit.
- Deadline handling, buffered reads and closing stay in `net`, written once for
  every backend.
- `net.Listen` is added to the API, backed by `stackTCPListen` and
  `stackTCPAccept`.
- No cgo stays in `net`, so its link flags no longer include `-llwip`.
- Test: a host-only test backend gives the strong symbols in-memory pipes, to
  exercise deadlines, close, partial reads and `ErrNoStack`. The mqtt, sntp and
  http host tests keep using real host sockets through the standard library.

## Phase 3: `net/backend/lwip` and `net/backend/lwip/bind`

- Move `lwip.go`, `netif.go`, `sys_arch.go`, the protocol-control-block code
  from `tcp.go` and `udp.go`, the DNS code, `Poll`, `NetInterface` and
  `RegisterNetDevice` into `net/backend/lwip`.
- `net/backend/lwip` exposes the TCP, UDP and lookup operations as plain
  functions with the `net.stack*` signatures (`lwip.TCPDial`, `lwip.TCPRead`,
  ...). It exports no `net.stack*` symbols itself.
- `net/backend/lwip/bind` holds the strong `net.stack*` definitions, each a
  one-line forwarder. Firmware selects lwIP with
  `import _ "net/backend/lwip/bind"`.
- `lwip.RegisterNetDevice(dev)` starts lwIP (and its background poller via
  `lwip.EnsureStartPoll`), registers the device and starts DHCP, as
  `net.RegisterNetDevice` does today.
- `stackTCPListen` returns unsupported. An lwIP listener is a separate effort.
- Breaking change: applications change `net.RegisterNetDevice` to
  `lwip.RegisterNetDevice` and add the `lwip/bind` import (`go lwip.Poll()` is
  optional since `EnsureStartPoll` starts it automatically). This affects the
  GIGA R1 main application, the esp32c3 Wi-Fi example, and the comments in the
  giga mqtt/https examples.
- Check: GIGA R1 firmware size before and after, and the esp32c3 Wi-Fi example
  build.

## Phase 4: TLS entry points in `crypto/tls`

`tls.Conn` stays one concrete type and holds a `uint32` handle. Every TLS
operation is a direct call to one of these weak entry points:

| Symbol | Used by |
| --- | --- |
| `tls.implDial(network, addr string, cfg *Config, deadline time.Time) (h uint32, err error)` | `Dial`, `DialWithDialer` |
| `tls.implClient(conn net.Conn, cfg *Config) (h uint32, err error)` | `Client` |
| `tls.implHandshake(h uint32, deadline time.Time) error` | `Conn.Handshake` |
| `tls.implRead(h uint32, b []byte, deadline time.Time) (int, error)` | `Conn.Read` |
| `tls.implWrite(h uint32, b []byte, deadline time.Time) (int, error)` | `Conn.Write` |
| `tls.implClose(h uint32) error` | `Conn.Close` |
| `tls.implState(h uint32) ConnectionState` | `Conn.ConnectionState` |

There is no runtime fallback. The default is chosen by the existing build tag,
and a driver may replace it at link time:

- With `enable_tls`, the defaults are mbedTLS. Its sessions move into a fixed
  table, and the handle is the slot number. Otherwise it is the same code with
  the same `Config` handling.
- With `!enable_tls`, every entry point returns `ErrTLSDisabled`, as the
  `tls_disabled.go` stubs do today.
- A strong definition of all seven symbols replaces the default, and
  `--gc-sections` drops the overridden mbedTLS code.
- Check: in the `enable_tls` host test, `Conn` methods reach the mbedTLS
  defaults, and `llvm-nm` shows them as `W`.

## Phase 5: WINC driver, board binding and `winc/tls`

### Driver: `drivers/microchip/winc/sockets.go`

- Generic socket methods using the firmware's socket protocol in
  `ModeNormal`, where the WINC runs its own IP stack and DHCP: create, bind,
  listen, accept, connect, send, receive, send-to, receive-from, close and host
  lookup.
- TLS dial: a socket opened with the firmware's TLS flag, with options for the
  server name (SNI) and for skipping certificate checks.
- Fixed, static socket tables at the firmware's limits of 7 TCP and 4 UDP
  sockets. The handle is the WINC socket number.
- Sends are split into chunks of at most 1400 bytes. Received data is copied
  straight from the chip into the caller's buffer, so no packet buffers are
  held in RAM.
- The driver's event handler calls `net.notify()` when a socket changes
  state.
- Ethernet mode stays, for larger chips that run lwIP over the WINC.

### Board binding: `board/adafruit/featherm0wifi`

- A new board package with the Feather M0 WiFi pins and its WINC wiring:
  SERCOM4 SPI (PA12 MISO, PB10 MOSI, PB11 SCK), CS PA06, IRQ PA21, RESET
  PA08 and ENABLE PA14.
- The board package itself exports no symbols. Its subpackage
  `featherm0wifi/netstack` holds the strong `net.stack*` forwarders to the
  board's device. Firmware selects the WINC sockets with
  `import _ "pkg.si-go.dev/board/adafruit/featherm0wifi/netstack"`, which
  keeps the board usable behind the mux later.
- `netstack` also defines `winc.boundTLSDial`, which forwards to the board's
  device. If nothing references it, the linker drops it.

### TLS package: `drivers/microchip/winc/tls`

- Firmware opts in with
  `import _ "pkg.si-go.dev/drivers/microchip/winc/tls"`.
- The package is named `tls`. It imports `crypto/tls` as `cryptotls` for
  `Config` and `ConnectionState`. A blank import in an application never
  collides with the application's own `crypto/tls` import.
- It holds strong definitions of the seven `tls.impl*` symbols:

| Symbol | WINC implementation |
| --- | --- |
| `implDial` | Calls `winc.boundTLSDial`, declared here as a weak symbol that returns "not bound" until the board provides it |
| `implRead`, `implWrite`, `implClose` | Forward to `net.stackTCPRead`, `stackTCPWrite` and `stackTCPClose`; WINC TLS sockets are ordinary sockets |
| `implHandshake` | Does nothing; the firmware finishes the handshake before the connect succeeds |
| `implState` | Reports the server name, `HandshakeComplete` and TLS 1.2 |
| `implClient` | Returns `ErrUnsupported`; the WINC cannot add TLS to an existing TCP connection |

- `Config` mapping, stated in the doc comments:

| `Config` field | WINC behavior |
| --- | --- |
| `ServerName` | Sent as SNI |
| `InsecureSkipVerify` | Firmware option that skips certificate checks |
| `RootCAs` | Not supported; the WINC checks against root certificates in its own flash |
| `Certificates` (client) | Not supported in this effort |

- Without the import, mbedTLS runs over the WINC sockets when built with
  `enable_tls`; otherwise `crypto/tls` returns `ErrTLSDisabled`.

### Documentation

`drivers/AGENTS.md` gains a section on backend bindings: both symbol families,
the handle rules, `net.notify`, and the import-for-side-effects pattern.

## Phase 6: Hardware validation

Hardware: Adafruit Feather M0 WiFi (J-Link with reset, and USB) and Pimoroni
Plasma 2350 W (USB only).

1. **Size.** Record Feather flash and RAM use in Ethernet mode with
   `net/device` only, then in `ModeNormal` with the socket backend and
   `winc/tls`.
2. **TCP and UDP.** The Feather runs a WPA2 access point with the WINC's
   built-in DHCP server, a TCP echo listener (`net.Listen`) and a UDP echo
   socket. The Plasma imports `lwip/bind`, joins, gets an address through
   `lwip.RegisterNetDevice`, dials the Feather with `net.Dial`, and checks the
   echoed data over both. This tests the WINC backend in both directions and
   lwIP dialing out.
3. **TLS.** The Feather, with `winc/tls` imported, makes an HTTPS GET to a
   public host with `tls.Dial`. This needs a network with internet access. If
   the root certificates in the WINC's flash do not cover the host, report it
   rather than turning off verification.
4. **Linking.** Build the Feather app with and without `winc/tls` and check
   with `llvm-nm`:
   - with the import, the `tls.impl*` symbols are `T` and no mbedTLS symbols
     are linked;
   - without it, the `W` defaults are linked;
   - in both, the `net.stack*` symbols are `T`.
5. **Dispatch.** Disassemble the Feather image to confirm `net.TCPConn.Read`
   calls the WINC forwarder directly, with no indirect branch.
6. **Regression.** verify.sh, the GIGA R1 build, and the mqtt, sntp and http
   host tests.

## Phase 7: `net/backend/mux`

Some boards have two networks, for example a WINC1500 and an Ethernet chip.
On a small part like the SAMD21 the realistic pair is two offload chips, such
as the WINC1500 and a WIZnet W5500 (the Adafruit Ethernet FeatherWing), since
lwIP plus mbedTLS do not fit in 32 KiB of RAM. On larger parts both devices can
instead register with lwIP as two interfaces, which needs no mux.

### Design

- `net/backend/mux` exports the strong `net.stack*` definitions. Firmware
  imports it for side effects in place of a single backend binding.
- It declares two sets of weak slot symbols, `mux.slot0TCPDial`,
  `mux.slot1TCPDial` and so on, one per `net.stack*` entry point. Their
  defaults return `ErrNoStack`. The board or application provides strong
  definitions that forward to each backend, the same one-line forwarders a
  single binding uses.
- Handles: the mux sets the top bit on handles from slot 1. Each
  `net.stack*` call branches on that bit, clears it, and calls the slot's
  function directly. That is one branch per call, with no interface or
  function-pointer dispatch.
- Routing: `stackTCPDial`, `stackUDPOpen` and `stackLookupIPv4` choose a slot
  with `mux.route(raddr) int`, a weak symbol. The default sends addresses
  inside slot 1's configured subnet (`mux.SetSlot1Subnet`) to slot 1 and
  everything else to slot 0. An application can replace `mux.route` with a
  strong definition.
- Listening: `stackTCPListen` binds on the slot chosen by the local address,
  or on slot 0 for an unspecified address.
- Notification: `net.notify()` takes no handle, so backends behind the mux need
  no change.
- TLS is not multiplexed. A board using the mux should leave out device TLS
  bindings such as `winc/tls`, so `crypto/tls` uses mbedTLS (with
  `enable_tls`) over whichever slot the route picks. Multiplexing the
  `tls.impl*` symbols the same way is possible later.

### Validation without hardware

No board with two networks is available, so phase 7 is checked without radios:

1. **Host tests.** Two fake backends provide strong slot definitions with
   in-memory pipes and distinct handle spaces. Tests cover routing by subnet,
   a replaced `mux.route`, handle tagging (including a slot handle that
   already uses bit 31, which must fail), deadlines and close on both slots,
   and `ErrNoStack` from an empty slot.
2. **Link checks.** A Feather build with the mux, WINC sockets in slot 0 and a
   stub slot 1: `llvm-nm` shows `net.stack*` and the slot-0 symbols as `T` and
   the slot-1 defaults as `W`.
3. **Dispatch.** Disassembly of `net.TCPConn.Read` shows a bit test and two
   direct calls, with no indirect branch.
4. **Size.** Record the mux's flash and RAM cost on the Feather.

A hardware test waits for a two-network board, such as a Feather M0 WiFi with
an Ethernet FeatherWing and a W5500 driver.

## Earlier results

The Plasma 2350 W radio checks passed on 2026-12-07, using the combined
Wi-Fi + Bluetooth firmware (`wb43439A0` 7.95.61) and the `cyw43_btfw_43439`
patch from the cyw43-driver repository:

| Check | Result |
| --- | --- |
| Wi-Fi startup | 610 ms |
| Wi-Fi scan | 13 networks in 489 ms |
| Bluetooth startup over the shared bus | Firmware loaded in 351 ms; Bluetooth 5.2 |
| Bluetooth LE scan | 842 reports from 32 devices in 5 s |
| Bluetooth advertising | The host PC saw `SiGo-Plasma` at about -60 dBm |

The WINC1500 has no Bluetooth radio, so the Bluetooth checks apply only to the
Plasma.

## Out of scope

- An lwIP TCP listener (separate effort).
- A W5500 driver. It would be a second socket backend in the same shape as the
  WINC's, and the first real hardware test for the mux.
- Multiplexing TLS between device offload and mbedTLS.
- WINC client certificates and host-provided root certificates.
