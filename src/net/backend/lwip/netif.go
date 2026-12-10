package lwip

/*
#include <lwip/netif.h>
#include <lwip/dhcp.h>
#include <lwip/ip_addr.h>
#include <lwip/etharp.h>
#include <netif/ethernet.h>
#include <stdlib.h>
#include <string.h>

extern err_t go_netif_init(struct netif *netif);
extern err_t go_netif_linkoutput(struct netif *netif, struct pbuf *p);

static inline struct netif* _go_netif_add(struct netif *n, void *state) {
    ip4_addr_t ipaddr, netmask, gw;
    IP4_ADDR(&ipaddr, 0, 0, 0, 0);
    IP4_ADDR(&netmask, 0, 0, 0, 0);
    IP4_ADDR(&gw, 0, 0, 0, 0);
    return netif_add(n, &ipaddr, &netmask, &gw, state, go_netif_init, ethernet_input);
}

static inline void _go_dhcp_start(struct netif *n) {
    dhcp_start(n);
}

static inline void _go_netif_set_hwaddr(struct netif *n, uint8_t *addr) {
    n->hwaddr_len = 6;
    memcpy(n->hwaddr, addr, 6);
}

static inline void _go_netif_set_mtu(struct netif *n, uint16_t mtu) {
    n->mtu = mtu;
}

static inline void _go_netif_set_flags(struct netif *n, uint8_t flags) {
    n->flags = flags;
}

static inline void _go_netif_set_output(struct netif *n) {
    n->output = etharp_output;
}

static inline void _go_netif_set_linkoutput(struct netif *n) {
    n->linkoutput = go_netif_linkoutput;
}

static inline struct netif* _go_netif_alloc(void) {
    return (struct netif*)calloc(1, sizeof(struct netif));
}
*/
import "C"
import (
	"net/device"
	"runtime"
	"unsafe"
)

func (ni *NetInterface) init() {
	raw := C._go_netif_alloc()
	if raw == nil {
		runtime.GC()
		raw = C._go_netif_alloc()
	}
	n := (*netif)(C._go_netif_add(raw, unsafe.Pointer(ni)))
	ni.iface = n
	n.SetDefault()
	n.SetUp()
	n.SetLinkUp()
	C._go_dhcp_start(n.raw())
}

//go:export goNetifInit go_netif_init
func goNetifInit(n *C.netif) C.err_t {
	iface := (*netif)(n)
	ni := (*NetInterface)(iface.State())

	if ni == nil || ni.device == nil {
		return C.err_t(errLowLevelNetifError)
	}

	mac, err := ni.device.MACAddress()
	if err != nil {
		return C.err_t(errLowLevelNetifError)
	}
	C._go_netif_set_hwaddr(iface.raw(), (*C.uint8_t)(unsafe.Pointer(&mac[0])))
	C._go_netif_set_mtu(iface.raw(), 1500)

	flags := uint8(netifFlagBroadcast | netifFlagEthARP | netifFlagLinkUp | netifFlagEthernet)
	C._go_netif_set_flags(iface.raw(), C.uint8_t(flags))

	C._go_netif_set_output(iface.raw())
	C._go_netif_set_linkoutput(iface.raw())

	return C.err_t(errOk)
}

//go:export goNetifLinkoutput go_netif_linkoutput
func goNetifLinkoutput(n *C.netif, p *C.pbuf) C.err_t {
	iface := (*netif)(n)
	ni := (*NetInterface)(iface.State())

	if ni == nil || ni.device == nil {
		return C.err_t(errLowLevelNetifError)
	}

	buf := (*packetBuffer)(p)
	totalLen := buf.TotalLen()
	if int(totalLen) > len(ni.txFrame) {
		return C.err_t(errBuf)
	}
	frame := ni.txFrame[:totalLen]
	if totalLen > 0 {
		buf.CopyPartial(unsafe.Pointer(&frame[0]), totalLen, 0)
	}

	if err := ni.device.SendEthernet(frame); err != nil {
		return C.err_t(errLowLevelNetifError)
	}
	return C.err_t(errOk)
}

// IPAddress returns the current IPv4 address assigned to this interface,
// or [4]byte{} if DHCP has not yet completed.
func (ni *NetInterface) IPAddress() [4]byte {
	if ni.iface == nil {
		return [4]byte{}
	}
	return ni.iface.IP4Addr()
}

func (ni *NetInterface) feedFrame(frame device.RxFrame) {
	if ni.iface == nil || len(frame.Data) == 0 {
		return
	}

	p := newPacketBuffer(packetBufferLayerRaw, uint16(len(frame.Data)), packetBufferTypePool)
	if p == nil {
		return
	}

	p.Take(unsafe.Pointer(&frame.Data[0]), uint16(len(frame.Data)))
	ni.iface.Input(p)
}
