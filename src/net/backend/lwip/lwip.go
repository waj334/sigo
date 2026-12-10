package lwip

// #cgo LDFLAGS: -llwip
/*
#include <lwip/init.h>
#include <lwip/ip_addr.h>
#include <lwip/netif.h>
#include <lwip/pbuf.h>
#include <lwip/tcp.h>
#include <lwip/timeouts.h>
#include <lwip/udp.h>
#include <lwip/dns.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

static inline void*     _go_pbuf_next(struct pbuf *p)    { return p->next; }
static inline void*     _go_pbuf_payload(struct pbuf *p)  { return p->payload; }
static inline uint16_t  _go_pbuf_tot_len(struct pbuf *p)  { return p->tot_len; }
static inline uint16_t  _go_pbuf_len(struct pbuf *p)      { return p->len; }
static inline uint8_t   _go_pbuf_type(struct pbuf *p)     { return p->type_internal; }
static inline uint8_t   _go_pbuf_flags(struct pbuf *p)    { return p->flags; }
static inline uint16_t  _go_pbuf_ref(struct pbuf *p)      { return (uint16_t)p->ref; }

static inline int32_t _go_pbuf_layer_transport() { return (int32_t)PBUF_TRANSPORT; }
static inline int32_t _go_pbuf_layer_ip()        { return (int32_t)PBUF_IP; }
static inline int32_t _go_pbuf_layer_link()      { return (int32_t)PBUF_LINK; }
static inline int32_t _go_pbuf_layer_raw_tx()    { return (int32_t)PBUF_RAW_TX; }
static inline int32_t _go_pbuf_layer_raw()       { return (int32_t)PBUF_RAW; }
static inline int32_t _go_pbuf_type_ram()        { return (int32_t)PBUF_RAM; }
static inline int32_t _go_pbuf_type_rom()        { return (int32_t)PBUF_ROM; }
static inline int32_t _go_pbuf_type_ref()        { return (int32_t)PBUF_REF; }
static inline int32_t _go_pbuf_type_pool()       { return (int32_t)PBUF_POOL; }

static inline void*     _go_netif_get_state(struct netif *n)   { return n->state; }
static inline uint16_t  _go_netif_mtu(struct netif *n)        { return n->mtu; }
static inline uint8_t   _go_netif_flags_get(struct netif *n)   { return n->flags; }
static inline uint8_t   _go_netif_hwaddr_len(struct netif *n)  { return n->hwaddr_len; }
static inline uint8_t*  _go_netif_hwaddr(struct netif *n)      { return n->hwaddr; }
static inline uint8_t   _go_netif_num(struct netif *n)         { return n->num; }
static inline char      _go_netif_name0(struct netif *n)       { return n->name[0]; }
static inline char      _go_netif_name1(struct netif *n)       { return n->name[1]; }
static inline uint32_t  _go_netif_ip4_addr(struct netif *n)    { return netif_ip4_addr(n)->addr; }

static inline uint8_t _go_netif_is_up(struct netif *n)       { return netif_is_up(n); }
static inline uint8_t _go_netif_is_link_up(struct netif *n)  { return netif_is_link_up(n); }

static inline uint8_t _go_netif_flag_up()         { return NETIF_FLAG_UP; }
static inline uint8_t _go_netif_flag_broadcast()   { return NETIF_FLAG_BROADCAST; }
static inline uint8_t _go_netif_flag_etharp()       { return NETIF_FLAG_ETHARP; }
static inline uint8_t _go_netif_flag_link_up()      { return NETIF_FLAG_LINK_UP; }
static inline uint8_t _go_netif_flag_ethernet()     { return NETIF_FLAG_ETHERNET; }
static inline uint8_t _go_netif_flag_igmp()         { return NETIF_FLAG_IGMP; }
static inline uint8_t _go_netif_flag_mld6()         { return NETIF_FLAG_MLD6; }

static inline void _go_tcp_backlog_delayed(struct tcp_pcb *pcb)  { tcp_backlog_delayed(pcb); }
static inline void _go_tcp_backlog_accepted(struct tcp_pcb *pcb) { tcp_backlog_accepted(pcb); }

static inline uint16_t _go_tcp_mss(struct tcp_pcb *pcb) { return tcp_mss(pcb); }
static inline uint16_t _go_tcp_sndbuf(struct tcp_pcb *pcb) { return tcp_sndbuf(pcb); }
static inline uint16_t _go_tcp_sndqueuelen(struct tcp_pcb *pcb) { return tcp_sndqueuelen(pcb); }
static inline void _go_tcp_nagle_disable(struct tcp_pcb *pcb) { tcp_nagle_disable(pcb); }
static inline void _go_tcp_nagle_enable(struct tcp_pcb *pcb) { tcp_nagle_enable(pcb); }
static inline bool _go_tcp_nagle_disabled(struct tcp_pcb *pcb) { return tcp_nagle_disabled(pcb); }
static inline struct tcp_pcb * _go_tcp_listen(struct tcp_pcb *pcb, uint8_t backlog, err_t *err) {
    return tcp_listen_with_backlog_and_err(pcb, backlog, err);
}
static inline uint16_t _go_tcp_local_port(struct tcp_pcb *pcb) { return pcb->local_port; }
static inline uint32_t _go_tcp_local_ip4(struct tcp_pcb *pcb) {
#if LWIP_IPV4 && LWIP_IPV6
    return ip_2_ip4(&pcb->local_ip)->addr;
#elif LWIP_IPV4
    return pcb->local_ip.addr;
#else
    return 0;
#endif
}

static inline uint16_t _go_tcp_remote_port(struct tcp_pcb *pcb) { return pcb->remote_port; }
static inline uint32_t _go_tcp_remote_ip4(struct tcp_pcb *pcb) {
#if LWIP_IPV4 && LWIP_IPV6
    return ip_2_ip4(&pcb->remote_ip)->addr;
#elif LWIP_IPV4
    return pcb->remote_ip.addr;
#else
    return 0;
#endif
}

static inline uint16_t _go_udp_local_port(struct udp_pcb *pcb) { return pcb->local_port; }
static inline uint32_t _go_udp_local_ip4(struct udp_pcb *pcb) {
#if LWIP_IPV4 && LWIP_IPV6
    return ip_2_ip4(&pcb->local_ip)->addr;
#elif LWIP_IPV4
    return pcb->local_ip.addr;
#else
    return 0;
#endif
}

static inline ip_addr_t _go_ip4_addr(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    ip_addr_t addr;
    IP4_ADDR(&addr, a, b, c, d);
    return addr;
}

static inline int8_t _go_dns_gethostbyname(const char *hostname, ip_addr_t *addr, void *found, void *callback_arg) {
    return (int8_t)dns_gethostbyname(hostname, addr, (dns_found_callback)found, callback_arg);
}

static inline uint32_t _go_dns_getserver_v4(uint8_t numdns) {
    const ip_addr_t *s = dns_getserver(numdns);
    if (s == NULL) return 0;
#if LWIP_IPV4 && LWIP_IPV6
    if (!IP_IS_V4(s)) return 0;
    return ip_2_ip4(s)->addr;
#elif LWIP_IPV4
    return s->addr;
#else
    return 0;
#endif
}

static inline uint32_t _go_ip_addr_get_v4(const ip_addr_t *addr) {
    if (addr == NULL) return 0;
#if LWIP_IPV4 && LWIP_IPV6
    if (!IP_IS_V4(addr)) return 0;
    return ip_2_ip4(addr)->addr;
#elif LWIP_IPV4
    return addr->addr;
#else
    return 0;
#endif
}
*/
import "C"
import (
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

var (
	packetBufferLayerTransport = packetBufferLayer(C._go_pbuf_layer_transport())
	packetBufferLayerIp        = packetBufferLayer(C._go_pbuf_layer_ip())
	packetBufferLayerLink      = packetBufferLayer(C._go_pbuf_layer_link())
	packetBufferLayerRawTx     = packetBufferLayer(C._go_pbuf_layer_raw_tx())
	packetBufferLayerRaw       = packetBufferLayer(C._go_pbuf_layer_raw())

	packetBufferTypeRam  = packetBufferType(C._go_pbuf_type_ram())
	packetBufferTypeRom  = packetBufferType(C._go_pbuf_type_rom())
	packetBufferTypeRef  = packetBufferType(C._go_pbuf_type_ref())
	packetBufferTypePool = packetBufferType(C._go_pbuf_type_pool())
)

const (
	tcpWriteFlagCopy = uint8(0x01)
	tcpWriteFlagMore = uint8(0x02)
)

type ipAddr struct {
	addr uint32
}

func (addr *ipAddr) raw() *C.ip_addr_t {
	return (*C.ip_addr_t)(unsafe.Pointer(addr))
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

type netif C.netif

func (n *netif) raw() *C.netif {
	return (*C.netif)(n)
}

type netifFlag uint8

var (
	netifFlagUp        = netifFlag(C._go_netif_flag_up())
	netifFlagBroadcast = netifFlag(C._go_netif_flag_broadcast())
	netifFlagEthARP    = netifFlag(C._go_netif_flag_etharp())
	netifFlagLinkUp    = netifFlag(C._go_netif_flag_link_up())
	netifFlagEthernet  = netifFlag(C._go_netif_flag_ethernet())
	netifFlagIGMP      = netifFlag(C._go_netif_flag_igmp())
	netifFlagMLD6      = netifFlag(C._go_netif_flag_mld6())
)

func (n *netif) SetDefault()           { C.netif_set_default(n.raw()) }
func (n *netif) SetUp()                { C.netif_set_up(n.raw()) }
func (n *netif) SetDown()              { C.netif_set_down(n.raw()) }
func (n *netif) SetLinkUp()            { C.netif_set_link_up(n.raw()) }
func (n *netif) SetLinkDown()          { C.netif_set_link_down(n.raw()) }
func (n *netif) Remove()               { C.netif_remove(n.raw()) }
func (n *netif) IsUp() bool            { return C._go_netif_is_up(n.raw()) != 0 }
func (n *netif) IsLinkUp() bool        { return C._go_netif_is_link_up(n.raw()) != 0 }
func (n *netif) MTU() uint16           { return uint16(C._go_netif_mtu(n.raw())) }
func (n *netif) Flags() netifFlag      { return netifFlag(C._go_netif_flags_get(n.raw())) }
func (n *netif) HWAddrLen() uint8      { return uint8(C._go_netif_hwaddr_len(n.raw())) }
func (n *netif) State() unsafe.Pointer { return C._go_netif_get_state(n.raw()) }
func (n *netif) Input(p *packetBuffer) lwipError {
	return lwipError(C.netif_input(p.raw(), n.raw()))
}

func (n *netif) IP4Addr() [4]byte {
	addr := uint32(C._go_netif_ip4_addr(n.raw()))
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
	C.lwip_init()
}

func lwipSysCheckTimeouts() {
	C.sys_check_timeouts()
}

func tcpNew() *tcpControlBlock {
	return (*tcpControlBlock)(C.tcp_new())
}

type packetBuffer C.pbuf

func newPacketBuffer(layer packetBufferLayer, length uint16, typ packetBufferType) *packetBuffer {
	return (*packetBuffer)(C.pbuf_alloc(int32(layer), length, int32(typ)))
}

func (p *packetBuffer) raw() *C.pbuf     { return (*C.pbuf)(p) }
func (p *packetBuffer) TotalLen() uint16 { return uint16(C._go_pbuf_tot_len(p.raw())) }
func (p *packetBuffer) Free() uint8      { return uint8(C.pbuf_free(p.raw())) }
func (p *packetBuffer) CopyPartial(data unsafe.Pointer, length uint16, offset uint16) uint16 {
	return uint16(C.pbuf_copy_partial(p.raw(), data, length, offset))
}
func (p *packetBuffer) Take(data unsafe.Pointer, length uint16) lwipError {
	return lwipError(C.pbuf_take(p.raw(), data, length))
}

type tcpControlBlock C.tcp_pcb

func (pcb *tcpControlBlock) raw() *C.tcp_pcb { return (*C.tcp_pcb)(pcb) }
func (pcb *tcpControlBlock) Close() error {
	return unwrapLwipError(lwipError(C.tcp_close(pcb.raw())))
}
func (pcb *tcpControlBlock) Abort() { C.tcp_abort(pcb.raw()) }
func (pcb *tcpControlBlock) Bind(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(C.tcp_bind(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *tcpControlBlock) Recved(length uint16)        { C.tcp_recved(pcb.raw(), length) }
func (pcb *tcpControlBlock) Arg(arg unsafe.Pointer)      { C.tcp_arg(pcb.raw(), arg) }
func (pcb *tcpControlBlock) SetRecv(fn unsafe.Pointer)   { C.tcp_recv(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetSent(fn unsafe.Pointer)   { C.tcp_sent(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetErr(fn unsafe.Pointer)    { C.tcp_err(pcb.raw(), fn) }
func (pcb *tcpControlBlock) SetAccept(fn unsafe.Pointer) { C.tcp_accept(pcb.raw(), fn) }

// Only the lwIP core calls Listen. Reuse the error out-parameter so passing its
// address through C does not force a fresh Go heap allocation on every listen.
var tcpListenError C.err_t

func (pcb *tcpControlBlock) Listen(backlog uint8) (*tcpControlBlock, error) {
	listener := C._go_tcp_listen(pcb.raw(), C.uint8_t(backlog), &tcpListenError)
	return (*tcpControlBlock)(listener), unwrapLwipError(lwipError(tcpListenError))
}
func (pcb *tcpControlBlock) BacklogDelayed()  { C._go_tcp_backlog_delayed(pcb.raw()) }
func (pcb *tcpControlBlock) BacklogAccepted() { C._go_tcp_backlog_accepted(pcb.raw()) }
func (pcb *tcpControlBlock) Connect(ipAddr *ipAddr, port uint16, connected unsafe.Pointer) error {
	return unwrapLwipError(lwipError(C.tcp_connect(pcb.raw(), ipAddr.raw(), port, connected)))
}
func (pcb *tcpControlBlock) Write(data []byte, apiflags uint8) error {
	return unwrapLwipError(lwipError(C.tcp_write(pcb.raw(), unsafe.Pointer(&data[0]), uint16(len(data)), apiflags)))
}
func (pcb *tcpControlBlock) Output() lwipError { return lwipError(C.tcp_output(pcb.raw())) }
func (pcb *tcpControlBlock) SndBuf() uint16    { return uint16(C._go_tcp_sndbuf(pcb.raw())) }
func (pcb *tcpControlBlock) LocalPort() int    { return int(C._go_tcp_local_port(pcb.raw())) }
func (pcb *tcpControlBlock) LocalIP4() [4]byte {
	raw := uint32(C._go_tcp_local_ip4(pcb.raw()))
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

func (pcb *tcpControlBlock) RemotePort() int { return int(C._go_tcp_remote_port(pcb.raw())) }
func (pcb *tcpControlBlock) RemoteIP4() [4]byte {
	raw := uint32(C._go_tcp_remote_ip4(pcb.raw()))
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

type udpControlBlock C.udp_pcb

func newUDPControlBlock() *udpControlBlock {
	return (*udpControlBlock)(C.udp_new())
}

func (pcb *udpControlBlock) raw() *C.udp_pcb { return (*C.udp_pcb)(pcb) }
func (pcb *udpControlBlock) Remove()         { C.udp_remove(pcb.raw()) }
func (pcb *udpControlBlock) Bind(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(C.udp_bind(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *udpControlBlock) Connect(ipaddr *ipAddr, port uint16) error {
	return unwrapLwipError(lwipError(C.udp_connect(pcb.raw(), ipaddr.raw(), port)))
}
func (pcb *udpControlBlock) Recv(fn unsafe.Pointer, arg unsafe.Pointer) {
	C.udp_recv(pcb.raw(), fn, arg)
}
func (pcb *udpControlBlock) LocalPort() int { return int(C._go_udp_local_port(pcb.raw())) }
func (pcb *udpControlBlock) LocalIP4() [4]byte {
	raw := uint32(C._go_udp_local_ip4(pcb.raw()))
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
	err = unwrapLwipError(lwipError(C.udp_sendto(pcb.raw(), p.raw(), ipaddr.raw(), port)))
	p.Free()
	return err
}

func (pcb *udpControlBlock) Send(data []byte) error {
	p, err := newUDPPacketBuffer(data)
	if err != nil {
		return err
	}
	err = unwrapLwipError(lwipError(C.udp_send(pcb.raw(), p.raw())))
	p.Free()
	return err
}

func dnsGetHostByName(name unsafe.Pointer, addr *ipAddr, callback unsafe.Pointer, arg unsafe.Pointer) lwipError {
	return lwipError(C._go_dns_gethostbyname(name, addr.raw(), callback, arg))
}

func dnsGetServerV4(idx uint8) [4]byte {
	addr := uint32(C._go_dns_getserver_v4(C.uint8_t(idx)))
	return [4]byte{byte(addr), byte(addr >> 8), byte(addr >> 16), byte(addr >> 24)}
}

func ipAddrGetV4(addr *ipAddr) [4]byte {
	if addr == nil {
		return [4]byte{}
	}
	raw := uint32(C._go_ip_addr_get_v4(addr.raw()))
	return [4]byte{byte(raw), byte(raw >> 8), byte(raw >> 16), byte(raw >> 24)}
}

//sigo:extern rand32 runtime.rand32
func rand32() uint32

//sigo:export lwipRand lwip_rand
func lwipRand() uint32 {
	return rand32()
}
