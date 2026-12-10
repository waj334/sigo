package http

import (
	"io"
	"net"
)

type serverBody struct {
	owner          *serverConn
	conn           net.Conn
	prefetch       []byte
	remaining      int64 // -1 for chunked; zero once framing is fully consumed.
	chunkRemaining int64
	chunkCRLF      bool
	expectContinue bool
	err            error
	line           [256]byte
	one            [1]byte
}

func (b *serverBody) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	if b.err != nil {
		return 0, b.err
	}
	if b.remaining == 0 {
		return 0, io.EOF
	}
	if b.expectContinue {
		b.expectContinue = false
		if !b.owner.response.sent {
			if err := serverWriteAll(b.conn, unsafeStringToBytes("HTTP/1.1 100 Continue\r\n\r\n")); err != nil {
				b.err = err
				return 0, err
			}
		}
	}
	if b.remaining > 0 {
		if int64(len(p)) > b.remaining {
			p = p[:b.remaining]
		}
		n, err := b.readData(p)
		b.remaining -= int64(n)
		if err != nil && b.remaining > 0 {
			b.err = err
		}
		return n, err
	}
	if b.chunkRemaining == 0 {
		if err := b.nextChunk(); err != nil {
			if err != io.EOF {
				b.err = err
			}
			return 0, err
		}
	}
	if int64(len(p)) > b.chunkRemaining {
		p = p[:b.chunkRemaining]
	}
	n, err := b.readData(p)
	b.chunkRemaining -= int64(n)
	if err != nil {
		b.err = err
	}
	return n, err
}

func (b *serverBody) readData(p []byte) (int, error) {
	if len(b.prefetch) > 0 {
		n := copy(p, b.prefetch)
		b.prefetch = b.prefetch[n:]
		return n, nil
	}
	if b.owner.readErr != nil {
		if b.owner.readErr == io.EOF {
			return 0, ErrUnexpectedEOF
		}
		return 0, b.owner.readErr
	}
	n, err := b.conn.Read(p)
	if err != nil {
		b.owner.readErr = err
		if err == io.EOF {
			err = ErrUnexpectedEOF
		}
	}
	if n == len(p) {
		// A Read may return its last bytes together with EOF. The requested
		// bytes are complete; subsequent framing reads observe readErr.
		return n, nil
	}
	if n == 0 && err == nil {
		err = io.ErrNoProgress
	}
	return n, err
}

func (b *serverBody) readByte() (byte, error) {
	n, err := b.readData(b.one[:])
	if n != 0 {
		return b.one[0], nil
	}
	return 0, err
}

func (b *serverBody) readLine() ([]byte, error) {
	for n := 0; n < len(b.line); n++ {
		v, err := b.readByte()
		if err != nil {
			return nil, err
		}
		if v == '\r' {
			v, err = b.readByte()
			if err != nil {
				return nil, err
			}
			if v != '\n' {
				return nil, ErrChunkedAfterRead
			}
			return b.line[:n], nil
		}
		if v == '\n' {
			return nil, ErrChunkedAfterRead
		}
		b.line[n] = v
	}
	return nil, ErrHeadersTooLarge
}

func (b *serverBody) nextChunk() error {
	if b.chunkCRLF {
		v, err := b.readByte()
		if err != nil {
			return err
		}
		if v != '\r' {
			return ErrChunkedAfterRead
		}
		v, err = b.readByte()
		if err != nil {
			return err
		}
		if v != '\n' {
			return ErrChunkedAfterRead
		}
	}
	line, err := b.readLine()
	if err != nil {
		return err
	}
	if !validHTTPValue(bytesToString(line)) {
		return ErrBadChunkSize
	}
	if i := indexByte(line, ';'); i >= 0 {
		line = line[:i]
	}
	n, ok := parseHexUint(line)
	if !ok || int64(n) < 0 {
		return ErrBadChunkSize
	}
	if n > 0 {
		b.chunkRemaining, b.chunkCRLF = int64(n), true
		return nil
	}
	// Trailer fields are bounded and discarded; framing fields are forbidden.
	for total, fields := 0, 0; ; fields++ {
		line, err := b.readLine()
		if err != nil {
			return err
		}
		total += len(line) + 2
		if total > len(b.owner.input) || fields > maxHeaders {
			return ErrHeadersTooLarge
		}
		if len(line) == 0 {
			b.remaining = 0
			return io.EOF
		}
		colon := indexByte(line, ':')
		if colon <= 0 {
			return ErrChunkedAfterRead
		}
		name := bytesToString(line[:colon])
		if !validHTTPToken(name) || !validHTTPValue(bytesToString(line[colon+1:])) || equalFoldASCII(name, "Content-Length") || equalFoldASCII(name, "Transfer-Encoding") || equalFoldASCII(name, "Host") {
			return ErrChunkedAfterRead
		}
	}
}
