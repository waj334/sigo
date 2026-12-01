// Package mqtt implements an MQTT 5.0 (and 3.1.1 CONNECT-compatible) client
// parameterized over concrete network connection and persistence storage types
// for zero-allocation embedded operation.
package mqtt

import "errors"

var (
	ErrNotConnected                 = errors.New("mqtt: client is not connected")
	ErrAlreadyConnected             = errors.New("mqtt: client is already connected")
	ErrUnexpectedPacketTypeReceived = errors.New("mqtt: unexpected packet type received")
	ErrInvalidArgument              = errors.New("mqtt: invalid argument")
	ErrMalformedPacket              = errors.New("mqtt: malformed control packet")
	ErrProtocolError                = errors.New("mqtt: protocol error")
	ErrPacketTooLarge               = errors.New("mqtt: packet exceeds maximum packet size")
	ErrBufferTooSmall               = errors.New("mqtt: buffer too small for packet")
	ErrTopicAliasInvalid            = errors.New("mqtt: topic alias invalid")
	ErrQoSNotSupported              = errors.New("mqtt: QoS exceeds server maximum QoS")
	ErrRetainNotSupported           = errors.New("mqtt: server does not support retained messages")
	ErrWildcardNotSupported         = errors.New("mqtt: server does not support wildcard subscriptions")
	ErrSubscriptionIDNotSupported   = errors.New("mqtt: server does not support subscription identifiers")
	ErrSharedSubNotSupported        = errors.New("mqtt: server does not support shared subscriptions")
	ErrNoPacketIDAvailable          = errors.New("mqtt: no packet identifier available")
	ErrNoWaiterSlot                 = errors.New("mqtt: too many concurrent pending requests")
	ErrSubscriptionsFull            = errors.New("mqtt: subscription table full")
	ErrEventChannelsFull            = errors.New("mqtt: event channel table full")
	ErrDuplicateEntry               = errors.New("mqtt: packet identifier already present in storage")
	ErrNoEntry                      = errors.New("mqtt: packet identifier not found in storage")
	ErrStorageFull                  = errors.New("mqtt: persistent storage capacity exhausted")
)

// ReasonCode is an MQTT 5.0 reason code (Section 2.4). Codes >= 0x80 indicate
// failure and satisfy the error interface.
type ReasonCode byte

const (
	ReasonSuccess                             ReasonCode = 0x00 // Normal disconnection / Granted QoS 0
	ReasonNormalDisconnection                 ReasonCode = 0x00
	ReasonGrantedQoS0                         ReasonCode = 0x00
	ReasonGrantedQoS1                         ReasonCode = 0x01
	ReasonGrantedQoS2                         ReasonCode = 0x02
	ReasonDisconnectWithWillMessage           ReasonCode = 0x04
	ReasonNoMatchingSubscribers               ReasonCode = 0x10
	ReasonNoSubscriptionExisted               ReasonCode = 0x11
	ReasonContinueAuthentication              ReasonCode = 0x18
	ReasonReAuthenticate                      ReasonCode = 0x19
	ReasonUnspecifiedError                    ReasonCode = 0x80
	ReasonMalformedPacket                     ReasonCode = 0x81
	ReasonProtocolError                       ReasonCode = 0x82
	ReasonImplementationSpecificError         ReasonCode = 0x83
	ReasonUnsupportedProtocolVersion          ReasonCode = 0x84
	ReasonClientIdentifierNotValid            ReasonCode = 0x85
	ReasonBadUserNameOrPassword               ReasonCode = 0x86
	ReasonNotAuthorized                       ReasonCode = 0x87
	ReasonServerUnavailable                   ReasonCode = 0x88
	ReasonServerBusy                          ReasonCode = 0x89
	ReasonBanned                              ReasonCode = 0x8A
	ReasonServerShuttingDown                  ReasonCode = 0x8B
	ReasonBadAuthenticationMethod             ReasonCode = 0x8C
	ReasonKeepAliveTimeout                    ReasonCode = 0x8D
	ReasonSessionTakenOver                    ReasonCode = 0x8E
	ReasonTopicFilterInvalid                  ReasonCode = 0x8F
	ReasonTopicNameInvalid                    ReasonCode = 0x90
	ReasonPacketIdentifierInUse               ReasonCode = 0x91
	ReasonPacketIdentifierNotFound            ReasonCode = 0x92
	ReasonReceiveMaximumExceeded              ReasonCode = 0x93
	ReasonTopicAliasInvalid                   ReasonCode = 0x94
	ReasonPacketTooLarge                      ReasonCode = 0x95
	ReasonMessageRateTooHigh                  ReasonCode = 0x96
	ReasonQuotaExceeded                       ReasonCode = 0x97
	ReasonAdministrativeAction                ReasonCode = 0x98
	ReasonPayloadFormatInvalid                ReasonCode = 0x99
	ReasonRetainNotSupported                  ReasonCode = 0x9A
	ReasonQoSNotSupported                     ReasonCode = 0x9B
	ReasonUseAnotherServer                    ReasonCode = 0x9C
	ReasonServerMoved                         ReasonCode = 0x9D
	ReasonSharedSubscriptionsNotSupported     ReasonCode = 0x9E
	ReasonConnectionRateExceeded              ReasonCode = 0x9F
	ReasonMaximumConnectTime                  ReasonCode = 0xA0
	ReasonSubscriptionIdentifiersNotSupported ReasonCode = 0xA1
	ReasonWildcardSubscriptionsNotSupported   ReasonCode = 0xA2
)

// IsError reports whether r represents an unsuccessful outcome (0x80 or higher).
func (r ReasonCode) IsError() bool {
	return byte(r) >= 0x80
}

// asError boxes r into an error interface using static compile-time ReasonCode
// constants in .rodata, avoiding a 1-byte dynamic interface heap allocation.
func (r ReasonCode) asError() error {
	switch r {
	case ReasonSuccess:
		return ReasonSuccess
	case ReasonGrantedQoS1:
		return ReasonGrantedQoS1
	case ReasonGrantedQoS2:
		return ReasonGrantedQoS2
	case ReasonDisconnectWithWillMessage:
		return ReasonDisconnectWithWillMessage
	case ReasonNoMatchingSubscribers:
		return ReasonNoMatchingSubscribers
	case ReasonNoSubscriptionExisted:
		return ReasonNoSubscriptionExisted
	case ReasonContinueAuthentication:
		return ReasonContinueAuthentication
	case ReasonReAuthenticate:
		return ReasonReAuthenticate
	case ReasonUnspecifiedError:
		return ReasonUnspecifiedError
	case ReasonMalformedPacket:
		return ReasonMalformedPacket
	case ReasonProtocolError:
		return ReasonProtocolError
	case ReasonImplementationSpecificError:
		return ReasonImplementationSpecificError
	case ReasonUnsupportedProtocolVersion:
		return ReasonUnsupportedProtocolVersion
	case ReasonClientIdentifierNotValid:
		return ReasonClientIdentifierNotValid
	case ReasonBadUserNameOrPassword:
		return ReasonBadUserNameOrPassword
	case ReasonNotAuthorized:
		return ReasonNotAuthorized
	case ReasonServerUnavailable:
		return ReasonServerUnavailable
	case ReasonServerBusy:
		return ReasonServerBusy
	case ReasonBanned:
		return ReasonBanned
	case ReasonServerShuttingDown:
		return ReasonServerShuttingDown
	case ReasonBadAuthenticationMethod:
		return ReasonBadAuthenticationMethod
	case ReasonKeepAliveTimeout:
		return ReasonKeepAliveTimeout
	case ReasonSessionTakenOver:
		return ReasonSessionTakenOver
	case ReasonTopicFilterInvalid:
		return ReasonTopicFilterInvalid
	case ReasonTopicNameInvalid:
		return ReasonTopicNameInvalid
	case ReasonPacketIdentifierInUse:
		return ReasonPacketIdentifierInUse
	case ReasonPacketIdentifierNotFound:
		return ReasonPacketIdentifierNotFound
	case ReasonReceiveMaximumExceeded:
		return ReasonReceiveMaximumExceeded
	case ReasonTopicAliasInvalid:
		return ReasonTopicAliasInvalid
	case ReasonPacketTooLarge:
		return ReasonPacketTooLarge
	case ReasonMessageRateTooHigh:
		return ReasonMessageRateTooHigh
	case ReasonQuotaExceeded:
		return ReasonQuotaExceeded
	case ReasonAdministrativeAction:
		return ReasonAdministrativeAction
	case ReasonPayloadFormatInvalid:
		return ReasonPayloadFormatInvalid
	case ReasonRetainNotSupported:
		return ReasonRetainNotSupported
	case ReasonQoSNotSupported:
		return ReasonQoSNotSupported
	case ReasonUseAnotherServer:
		return ReasonUseAnotherServer
	case ReasonServerMoved:
		return ReasonServerMoved
	case ReasonSharedSubscriptionsNotSupported:
		return ReasonSharedSubscriptionsNotSupported
	case ReasonConnectionRateExceeded:
		return ReasonConnectionRateExceeded
	case ReasonMaximumConnectTime:
		return ReasonMaximumConnectTime
	case ReasonSubscriptionIdentifiersNotSupported:
		return ReasonSubscriptionIdentifiersNotSupported
	case ReasonWildcardSubscriptionsNotSupported:
		return ReasonWildcardSubscriptionsNotSupported
	default:
		return ReasonUnspecifiedError
	}
}

func (r ReasonCode) Error() string {
	switch r {
	case ReasonSuccess:
		return "mqtt: success"
	case ReasonGrantedQoS1:
		return "mqtt: granted QoS 1"
	case ReasonGrantedQoS2:
		return "mqtt: granted QoS 2"
	case ReasonDisconnectWithWillMessage:
		return "mqtt: disconnect with will message"
	case ReasonNoMatchingSubscribers:
		return "mqtt: no matching subscribers"
	case ReasonNoSubscriptionExisted:
		return "mqtt: no subscription existed"
	case ReasonContinueAuthentication:
		return "mqtt: continue authentication"
	case ReasonReAuthenticate:
		return "mqtt: re-authenticate"
	case ReasonUnspecifiedError:
		return "mqtt: unspecified error"
	case ReasonMalformedPacket:
		return "mqtt: malformed packet"
	case ReasonProtocolError:
		return "mqtt: protocol error"
	case ReasonImplementationSpecificError:
		return "mqtt: implementation specific error"
	case ReasonUnsupportedProtocolVersion:
		return "mqtt: unsupported protocol version"
	case ReasonClientIdentifierNotValid:
		return "mqtt: client identifier not valid"
	case ReasonBadUserNameOrPassword:
		return "mqtt: bad user name or password"
	case ReasonNotAuthorized:
		return "mqtt: not authorized"
	case ReasonServerUnavailable:
		return "mqtt: server unavailable"
	case ReasonServerBusy:
		return "mqtt: server busy"
	case ReasonBanned:
		return "mqtt: banned"
	case ReasonServerShuttingDown:
		return "mqtt: server shutting down"
	case ReasonBadAuthenticationMethod:
		return "mqtt: bad authentication method"
	case ReasonKeepAliveTimeout:
		return "mqtt: keep alive timeout"
	case ReasonSessionTakenOver:
		return "mqtt: session taken over"
	case ReasonTopicFilterInvalid:
		return "mqtt: topic filter invalid"
	case ReasonTopicNameInvalid:
		return "mqtt: topic name invalid"
	case ReasonPacketIdentifierInUse:
		return "mqtt: packet identifier in use"
	case ReasonPacketIdentifierNotFound:
		return "mqtt: packet identifier not found"
	case ReasonReceiveMaximumExceeded:
		return "mqtt: receive maximum exceeded"
	case ReasonTopicAliasInvalid:
		return "mqtt: topic alias invalid"
	case ReasonPacketTooLarge:
		return "mqtt: packet too large"
	case ReasonMessageRateTooHigh:
		return "mqtt: message rate too high"
	case ReasonQuotaExceeded:
		return "mqtt: quota exceeded"
	case ReasonAdministrativeAction:
		return "mqtt: administrative action"
	case ReasonPayloadFormatInvalid:
		return "mqtt: payload format invalid"
	case ReasonRetainNotSupported:
		return "mqtt: retain not supported"
	case ReasonQoSNotSupported:
		return "mqtt: QoS not supported"
	case ReasonUseAnotherServer:
		return "mqtt: use another server"
	case ReasonServerMoved:
		return "mqtt: server moved"
	case ReasonSharedSubscriptionsNotSupported:
		return "mqtt: shared subscriptions not supported"
	case ReasonConnectionRateExceeded:
		return "mqtt: connection rate exceeded"
	case ReasonMaximumConnectTime:
		return "mqtt: maximum connect time"
	case ReasonSubscriptionIdentifiersNotSupported:
		return "mqtt: subscription identifiers not supported"
	case ReasonWildcardSubscriptionsNotSupported:
		return "mqtt: wildcard subscriptions not supported"
	default:
		return "mqtt: unknown reason code"
	}
}
