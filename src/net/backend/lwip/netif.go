package lwip

import (
	lwipc "c/./lwip_headers.h"
	"net/device"
	"runtime"
	"unsafe"
)

func (ni *NetInterface) init() {
	raw := (*lwipc.netif)(lwipc.calloc(1, lwipc.sizeof_struct_netif))
	if raw == nil {
		runtime.GC()
		raw = (*lwipc.netif)(lwipc.calloc(1, lwipc.sizeof_struct_netif))
	}
	var zeroIP lwipc.ip4_addr_t
	n := (*netif)(lwipc.netif_add(raw, &zeroIP, &zeroIP, &zeroIP, unsafe.Pointer(ni), goNetifInit, lwipc.ethernet_input))
	ni.iface = n
	n.SetDefault()
	n.SetUp()
	n.SetLinkUp()
	lwipc.dhcp_start(n.raw())
}

func goNetifInit(n *lwipc.netif) lwipc.err_t {
	iface := (*netif)(n)
	ni := (*NetInterface)(iface.State())

	if ni == nil || ni.device == nil {
		return lwipc.err_t(errLowLevelNetifError)
	}

	mac, err := ni.device.MACAddress()
	if err != nil {
		return lwipc.err_t(errLowLevelNetifError)
	}
	n.hwaddr_len = 6
	for i := 0; i < 6; i++ {
		n.hwaddr[i] = mac[i]
	}
	n.mtu = 1500
	n.flags = uint8(netifFlagBroadcast | netifFlagEthARP | netifFlagLinkUp | netifFlagEthernet)
	n.output = lwipc.etharp_output
	n.linkoutput = goNetifLinkoutput

	return lwipc.err_t(errOk)
}

func goNetifLinkoutput(n *lwipc.netif, p *lwipc.pbuf) lwipc.err_t {
	iface := (*netif)(n)
	ni := (*NetInterface)(iface.State())

	if ni == nil || ni.device == nil {
		return lwipc.err_t(errLowLevelNetifError)
	}

	buf := (*packetBuffer)(p)
	totalLen := buf.TotalLen()
	if int(totalLen) > len(ni.txFrame) {
		return lwipc.err_t(errBuf)
	}
	frame := ni.txFrame[:totalLen]
	if totalLen > 0 {
		buf.CopyPartial(unsafe.Pointer(&frame[0]), totalLen, 0)
	}

	if err := ni.device.SendEthernet(frame); err != nil {
		return lwipc.err_t(errLowLevelNetifError)
	}
	return lwipc.err_t(errOk)
}

// IPAddress returns the current IPv4 address assigned to this interface,
// or [4]byte{} if DHCP has not yet completed.
func (ni *NetInterface) IPAddress() [4]byte {
	if ni.iface == nil {
		return [4]byte{}
	}
	return ni.iface.IP4Addr()
}

// SetStaticIP stops DHCP on ni and configures a static IPv4 address, netmask,
// and default gateway.
func (ni *NetInterface) SetStaticIP(ip, netmask, gw [4]byte) {
	queueOperation(func() {
		if ni.iface == nil {
			return
		}
		lwipc.dhcp_stop(ni.iface.raw())
		var ipAddr, maskAddr, gwAddr lwipc.ip4_addr_t
		ipAddr.addr = uint32(ip[0]) | uint32(ip[1])<<8 | uint32(ip[2])<<16 | uint32(ip[3])<<24
		maskAddr.addr = uint32(netmask[0]) | uint32(netmask[1])<<8 | uint32(netmask[2])<<16 | uint32(netmask[3])<<24
		gwAddr.addr = uint32(gw[0]) | uint32(gw[1])<<8 | uint32(gw[2])<<16 | uint32(gw[3])<<24
		lwipc.netif_set_addr(ni.iface.raw(), &ipAddr, &maskAddr, &gwAddr)
	})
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
