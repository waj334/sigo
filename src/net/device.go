package net

import "net/device"

// RxFrame is a received Ethernet frame; see device.RxFrame.
type RxFrame = device.RxFrame

// NetDevice is an Ethernet device a network stack sends and receives raw
// frames through; see device.NetDevice.
type NetDevice = device.NetDevice
