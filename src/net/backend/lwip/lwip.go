package lwip

//sigo:clib lwip

import (
	lwipc "C/./lwip_headers.h"
	"net/device"
	"unsafe"
)

type lwipError int8

func (e lwipError) Error() string {
	switch e {
	case errOk:
		return "No error, everything OK"
	case errMem:
		return "Out of memory error"
	case errBuf:
		return "Buffer error"
	case errTimeout:
		return "Timeout"
	case errRoute:
		return "Routing problem"
	case errInProgress:
		return "Operation in progress"
	case errValue:
		return "Illegal value"
	case errWouldBlock:
		return "Operation would block"
	case errAddressInUse:
		return "Address in use"
	case errAlreadyConnecting:
		return "Already connecting"
	case errConnectionAlreadyEstablished:
		return "Conn already established"
	case errNotConnected:
		return "Not connected"
	case errLowLevelNetifError:
		return "Low-level netif error"
	case errConnectionAborted:
		return "Connection aborted"
	case errConnectionReset:
		return "Connection reset"
	case errConnectionClosed:
		return "Connection closed"
	case errIllegalArgument:
		return "Illegal argument"
	default:
		return "unknown lwip error"
	}
}

func unwrapLwipError(err lwipError) error {
	if err == errOk {
		return nil
	}
	return err
}

const (
	errOk                           = lwipError(0)
	errMem                          = lwipError(-1)
	errBuf                          = lwipError(-2)
	errTimeout                      = lwipError(-3)
	errRoute                        = lwipError(-4)
	errInProgress                   = lwipError(-5)
	errValue                        = lwipError(-6)
	errWouldBlock                   = lwipError(-7)
	errAddressInUse                 = lwipError(-8)
	errAlreadyConnecting            = lwipError(-9)
	errConnectionAlreadyEstablished = lwipError(-10)
	errNotConnected                 = lwipError(-11)
	errLowLevelNetifError           = lwipError(-12)
	errConnectionAborted            = lwipError(-13)
	errConnectionReset              = lwipError(-14)
	errConnectionClosed             = lwipError(-15)
	errIllegalArgument              = lwipError(-16)
)

type packetBufferLayer uint16
type packetBufferType uint16

const (
	packetBufferLayerTransport = packetBufferLayer(lwipc.PBUF_TRANSPORT)
	packetBufferLayerIp        = packetBufferLayer(lwipc.PBUF_IP)
	packetBufferLayerLink      = packetBufferLayer(lwipc.PBUF_LINK)
	packetBufferLayerRawTx     = packetBufferLayer(lwipc.PBUF_RAW_TX)
	packetBufferLayerRaw       = packetBufferLayer(lwipc.PBUF_RAW)

	packetBufferTypeRam  = packetBufferType(lwipc.PBUF_RAM)
	packetBufferTypeRom  = packetBufferType(lwipc.PBUF_ROM)
	packetBufferTypeRef  = packetBufferType(lwipc.PBUF_REF)
	packetBufferTypePool = packetBufferType(lwipc.PBUF_POOL)
)

const (
	tcpWriteFlagCopy = uint8(0x01)
	tcpWriteFlagMore = uint8(0x02)
)

type ipAddr struct {
	addr uint32
}

func (addr *ipAddr) raw() *lwipc.ip_addr_t {
	return (*lwipc.ip_addr_t)(unsafe.Pointer(addr))
}

func newIP4Addr(a, b, c, d byte) ipAddr {
	var addr ipAddr
	p := (*[4]byte)(unsafe.Pointer(&addr))
	p[0] = a
	p[1] = b
	p[2] = c
	p[3] = d
	return addr
}

type netif lwipc.netif

func (n *netif) raw() *lwipc.netif {
	return (*lwipc.netif)(n)
}

type netifFlag uint8

const (
	netifFlagUp        = netifFlag(lwipc.NETIF_FLAG_UP)
	netifFlagBroadcast = netifFlag(lwipc.NETIF_FLAG_BROADCAST)
	netifFlagEthARP    = netifFlag(lwipc.NETIF_FLAG_ETHARP)
	netifFlagLinkUp    = netifFlag(lwipc.NETIF_FLAG_LINK_UP)
	netifFlagEthernet  = netifFlag(lwipc.NETIF_FLAG_ETHERNET)
	netifFlagIGMP      = netifFlag(lwipc.NETIF_FLAG_IGMP)
	netifFlagMLD6      = netifFlag(lwipc.NETIF_FLAG_MLD6)
)

func (n *netif) SetDefault()           { lwipc.netif_set_default(n.raw()) }
func (n *netif) SetUp()                { lwipc.netif_set_up(n.raw()) }
func (n *netif) SetDown()              { lwipc.netif_set_down(n.raw()) }
func (n *netif) SetLinkUp()            { lwipc.netif_set_link_up(n.raw()) }
func (n *netif) SetLinkDown()          { lwipc.netif_set_link_down(n.raw()) }
func (n *netif) Remove()               { lwipc.netif_remove(n.raw()) }
func (n *netif) IsUp() bool            { return (n.raw().flags & uint8(lwipc.NETIF_FLAG_UP)) != 0 }
func (n *netif) IsLinkUp() bool        { return (n.raw().flags & uint8(lwipc.NETIF_FLAG_LINK_UP)) != 0 }
func (n *netif) MTU() uint16           { return n.raw().mtu }
func (n *netif) Flags() netifFlag      { return netifFlag(n.raw().flags) }
func (n *netif) HWAddrLen() uint8      { return n.raw().hwaddr_len }
func (n *netif) State() unsafe.Pointer { return n.raw().state }
func (n *netif) Input(p *packetBuffer) lwipError {
	return lwipError(lwipc.netif_input(p.raw(), n.raw()))
}

func (n *netif) IP4Addr() [4]byte {
	addr := n.raw().ip_addr.addr
	return [4]byte{byte(addr), byte(addr >> 8), byte(addr >> 16), byte(addr >> 24)}
}

// NetInterface pairs an lwIP netif with its backing network device and
// per-interface receive channel.
type NetInterface struct {
	iface  *netif
	device device.NetDevice
	rx     chan device.RxFrame
	// Link output runs only on the lwIP core. Reuse an Ethernet MTU-sized
	// staging buffer instead of allocating a Go slice for every TCP ACK.
	txFrame [1536]byte
}

func (ni *NetInterface) Device() device.NetDevice {
	return ni.device
}

func lwipInit() {
	lwipc.lwip_init()
}

func lwipSysCheckTimeouts() {
	lwipc.sys_check_timeouts()
}

func tcpNew() *tcpControlBlock {
	return (*tcpControlBlock)(lwipc.tcp_new())
}

type packetBuffer lwipc.pbuf

func newPacketBuffer(layer packetBufferLayer, length uint16, typ packetBufferType) *packetBuffer {
	return (*packetBuffer)(lwipc.pbuf_alloc(lwipc.pbuf_layer(layer), length, lwipc.pbuf_type(typ)))
}

func (p *packetBuffer) raw() *lwipc.pbuf { return (*lwipc.pbuf)(p) }
func (p *packetBuffer) TotalLen() uint16 { return p.raw().tot_len }
func (p *packetBuffer) Free() uint8      { return lwipc.pbuf_free(p.raw()) }
func (p *packetBuffer) CopyPartial(data unsafe.Pointer, length uint16, offset uint16) uint16 {
	return lwipc.pbuf_copy_partial(p.raw(), data, length, offset)
}
func (p *packetBuffer) Take(data unsafe.Pointer, length uint16) lwipError {
	return lwipError(lwipc.pbuf_take(p.raw(), data, length))
}

type tcpControlBlock lwipc.tcp_pcb

func (pcb *tcpControlBlock) raw() *lwipc.tcp_pcb { return (*lwipc.tcp_pcb)(pcb) }
func (pcb *tcpControlBlock) Close() error {
	return unwrapLwipError(lwipError(lwipc.tcp_close(pcb.raw())))
}
func (pcb *tcpControlBlock) Abort() { lwipc.tcp_abort(pcb.raw()) }
func (pcb *tcpControlBlock) Bind(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(lwipc.tcp_bind(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *tcpControlBlock) Recved(length uint16)        { lwipc.tcp_recved(pcb.raw(), length) }
func (pcb *tcpControlBlock) Arg(arg unsafe.Pointer)      { lwipc.tcp_arg(pcb.raw(), arg) }
func (pcb *tcpControlBlock) SetRecv(fn unsafe.Pointer)   { lwipc.tcp_recv(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetSent(fn unsafe.Pointer)   { lwipc.tcp_sent(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetErr(fn unsafe.Pointer)    { lwipc.tcp_err(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetAccept(fn unsafe.Pointer) { lwipc.tcp_accept(pcb.raw(), fn) }

// Only the lwIP core calls Listen. Reuse the error out-parameter so passing its
// address through C does not force a fresh Go heap allocation on every listen.
var tcpListenError lwipc.err_t

func (pcb *tcpControlBlock) Listen(backlog uint8) (*tcpControlBlock, error) {
	listener := lwipc.tcp_listen_with_backlog_and_err(pcb.raw(), backlog, &tcpListenError)
	return (*tcpControlBlock)(listener), unwrapLwipError(lwipError(tcpListenError))
}
func (pcb *tcpControlBlock) BacklogDelayed()  {}
func (pcb *tcpControlBlock) BacklogAccepted() {}
func (pcb *tcpControlBlock) Connect(ipAddr *ipAddr, port uint16, connected unsafe.Pointer) error {
	return unwrapLwipError(lwipError(lwipc.tcp_connect(pcb.raw(), ipAddr.raw(), port, connected)))
}
func (pcb *tcpControlBlock) Write(data []byte, apiflags uint8) error {
	return unwrapLwipError(lwipError(lwipc.tcp_write(pcb.raw(), unsafe.Pointer(&data[0]), uint16(len(data)), apiflags)))
}
func (pcb *tcpControlBlock) Output() lwipError { return lwipError(lwipc.tcp_output(pcb.raw())) }
func (pcb *tcpControlBlock) SndBuf() uint16    { return uint16(pcb.raw().snd_buf) }
func (pcb *tcpControlBlock) LocalPort() int    { return int(pcb.raw().local_port) }
func (pcb *tcpControlBlock) LocalIP4() [4]byte {
	raw := pcb.raw().local_ip.addr
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

func (pcb *tcpControlBlock) RemotePort() int { return int(pcb.raw().remote_port) }
func (pcb *tcpControlBlock) RemoteIP4() [4]byte {
	raw := pcb.raw().remote_ip.addr
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

type udpControlBlock lwipc.udp_pcb

func newUDPControlBlock() *udpControlBlock {
	return (*udpControlBlock)(lwipc.udp_new())
}

func (pcb *udpControlBlock) raw() *lwipc.udp_pcb { return (*lwipc.udp_pcb)(pcb) }
func (pcb *udpControlBlock) Remove()             { lwipc.udp_remove(pcb.raw()) }
func (pcb *udpControlBlock) Bind(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(lwipc.udp_bind(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *udpControlBlock) Connect(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(lwipc.udp_connect(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *udpControlBlock) Recv(fn unsafe.Pointer, arg unsafe.Pointer) {
	lwipc.udp_recv(pcb.raw(), fn, arg)
}
func (pcb *udpControlBlock) LocalPort() int { return int(pcb.raw().local_port) }
func (pcb *udpControlBlock) LocalIP4() [4]byte {
	raw := pcb.raw().local_ip.addr
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

func newUDPPacketBuffer(data []byte) (*packetBuffer, error) {
	if len(data) > 0xffff {
		return nil, errIllegalArgument
	}
	p := newPacketBuffer(packetBufferLayerTransport, uint16(len(data)), packetBufferTypeRam)
	if p == nil {
		return nil, errMem
	}
	if len(data) > 0 {
		if err := p.Take(unsafe.Pointer(&data[0]), uint16(len(data))); err != errOk {
			p.Free()
			return nil, err
		}
	}
	return p, nil
}

func (pcb *udpControlBlock) Sendto(data []byte, ipaddr *ipAddr, port uint16) error {
	p, err := newUDPPacketBuffer(data)
	if err != nil {
		return err
	}
	err = unwrapLwipError(lwipError(lwipc.udp_sendto(pcb.raw(), p.raw(), ipaddr.raw(), port)))
	p.Free()
	return err
}

func (pcb *udpControlBlock) Send(data []byte) error {
	p, err := newUDPPacketBuffer(data)
	if err != nil {
		return err
	}
	err = unwrapLwipError(lwipError(lwipc.udp_send(pcb.raw(), p.raw())))
	p.Free()
	return err
}

func dnsGetHostByName(name unsafe.Pointer, addr *ipAddr, callback unsafe.Pointer, arg unsafe.Pointer) lwipError {
	return lwipError(lwipc.dns_gethostbyname((*int8)(name), addr.raw(), callback, arg))
}

func dnsGetServerV4(idx uint8) [4]byte {
	s := lwipc.dns_getserver(idx)
	if s == nil {
		return [4]byte{}
	}
	addr := s.addr
	return [4]byte{byte(addr), byte(addr >> 8), byte(addr >> 16), byte(addr >> 24)}
}

func ipAddrGetV4(addr *ipAddr) [4]byte {
	if addr == nil {
		return [4]byte{}
	}
	raw := addr.raw().addr
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

//sigo:extern rand32 runtime.rand32
func rand32() uint32

//sigo:export lwipRand lwip_rand
func lwipRand() uint32 {
	return rand32()
}
