package mcpserver

import (
	"context"
	"sort"
	"strings"
	"sync"
	"time"
)

// Logs (plan section 6): output an agent reads by cursor instead of being
// sent it. Each source is a ring of lines; a cursor is the number of the
// next line to read, counting from 0 at the server's start, so it only
// grows. A reader that falls behind the ring is told how many lines it
// missed and resumes at the oldest kept.
//
// Sources:
//   - console: the debugger's console (GDB, the goroutine middleware,
//     program output that reaches the debug adapter, such as QEMU
//     semihosting), from the debug sessions.
//   - serial: the board's serial port, through a 'sigoc monitor' child.
//   - sigoc: the log lines of build, flash and test (compiler and
//     programmer output).

// Log sources.
const (
	sourceConsole = "console"
	sourceSerial  = "serial"
	sourceSigoc   = "sigoc"
)

var logSources = []string{sourceConsole, sourceSerial, sourceSigoc}

const (
	ringLines    = 10000
	maxLineBytes = 4096
)

// ring is one source's lines.
type ring struct {
	mu      sync.Mutex
	lines   []logLine
	first   int // the cursor of lines[0]
	partial string
	changed chan struct{}
	// sessions: the debug sessions whose lines it holds, for tagging
	// merged reads once there are several.
	sessions map[int]bool
}

// logLine is a line and the debug session it came from (0: none).
// status marks a line about the source rather than from it (the serial
// monitor's "port closed" and the like).
type logLine struct {
	text   string
	sess   int
	status bool
}

func newRing() *ring { return &ring{changed: make(chan struct{}), sessions: map[int]bool{}} }

// write adds text, split into lines; an unfinished line waits for the rest.
func (r *ring) write(text string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.writeLocked(text)
}

func (r *ring) writeLocked(text string) {
	r.writeTagged(text, 0)
}

func (r *ring) writeTagged(text string, sess int) {
	if sess != 0 {
		r.sessions[sess] = true
	}
	text = r.partial + text
	parts := strings.Split(text, "\n")
	r.partial = parts[len(parts)-1]
	if len(r.partial) > maxLineBytes {
		parts = append(parts[:len(parts)-1], r.partial, "")
		r.partial = ""
	}
	// A change to the unfinished line counts: a console shows a prompt
	// before its newline.
	added := text != ""
	for _, l := range parts[:len(parts)-1] {
		l = strings.TrimRight(l, "\r")
		if len(l) > maxLineBytes {
			l = l[:maxLineBytes] + "…"
		}
		r.lines = append(r.lines, logLine{text: l, sess: sess})
	}
	// Trim in steps, not per line: a full ring would otherwise copy every
	// line on every write.
	if over := len(r.lines) - ringLines; over > ringLines/10 {
		r.lines = append(r.lines[:0], r.lines[over:]...)
		r.first += over
	}
	if added {
		close(r.changed)
		r.changed = make(chan struct{})
	}
}

// line adds one whole line. An unfinished line written before it stays
// unfinished, after it: a status line doesn't split the output.
func (r *ring) line(text string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	partial := r.partial
	r.partial = ""
	r.writeLocked(strings.TrimRight(text, "\n") + "\n")
	r.partial = partial
}

// statusLine adds a whole status line: about the source, not from it.
func (r *ring) statusLine(text string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	partial := r.partial
	r.partial = ""
	r.writeLocked(strings.TrimRight(text, "\n") + "\n")
	r.lines[len(r.lines)-1].status = true
	r.partial = partial
}

// snapshot returns the lines from cursor (from the oldest kept, if cursor
// is behind), the cursor after them, the unfinished line and the channel
// closed at the next change.
func (r *ring) snapshot(cursor int) (lines []logLine, next int, partial string, changed <-chan struct{}) {
	r.mu.Lock()
	defer r.mu.Unlock()
	cursor = max(cursor, r.first)
	end := r.first + len(r.lines)
	if cursor < end {
		lines = append(lines, r.lines[cursor-r.first:]...)
	}
	return lines, end, r.partial, r.changed
}

// sessionLine adds a whole line from debug session sess.
func (r *ring) sessionLine(sess int, text string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	partial := r.partial
	r.partial = ""
	r.writeTagged(strings.TrimRight(text, "\n")+"\n", sess)
	r.partial = partial
}

// LogRead is a read from a source.
type LogRead struct {
	Source string   `json:"source"`
	Lines  []string `json:"lines"`
	// Sessions tags each line with its debug session (0: none), in a read
	// of every session's output once several sessions have written.
	Sessions []int `json:"sessions,omitempty" jsonschema:"each line's debug session (0: none), when several sessions wrote to this source"`
	// Next is the cursor to pass to read on from here.
	Next int `json:"next"`
	// Dropped lines were lost before this read: the reader fell behind.
	Dropped int `json:"dropped,omitempty"`
	// More lines are already there after these.
	More bool `json:"more,omitempty"`
}

// read returns up to n lines from cursor; a negative cursor means the
// last n lines. With sess, only that debug session's lines count. It waits
// up to wait for a line if there is none.
func (r *ring) read(ctx context.Context, cursor, n int, wait time.Duration, sess int) LogRead {
	deadline := time.Now().Add(wait)
	for {
		r.mu.Lock()
		end := r.first + len(r.lines)
		start := cursor
		out := LogRead{Lines: []string{}}
		if start < 0 {
			// The last n lines (of sess).
			start = end
			for k := 0; start > r.first && k < n; {
				start--
				if sess == 0 || r.lines[start-r.first].sess == sess {
					k++
				}
			}
		}
		if start < r.first {
			out.Dropped = r.first - start
			start = r.first
		}
		if start > end {
			start = end
		}
		tag := sess == 0 && len(r.sessions) > 1
		stop := start
		for ; stop < end && len(out.Lines) < n; stop++ {
			l := r.lines[stop-r.first]
			if sess != 0 && l.sess != sess {
				continue
			}
			out.Lines = append(out.Lines, l.text)
			if tag {
				out.Sessions = append(out.Sessions, l.sess)
			}
		}
		out.Next = stop
		out.More = false
		for k := stop; k < end; k++ {
			if sess == 0 || r.lines[k-r.first].sess == sess {
				out.More = true
				break
			}
		}
		ch := r.changed
		r.mu.Unlock()
		left := time.Until(deadline)
		if len(out.Lines) > 0 || out.Dropped > 0 || left <= 0 {
			return out
		}
		cursor = stop
		timer := time.NewTimer(left)
		select {
		case <-ch:
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return out
		}
		timer.Stop()
	}
}

// Logs are the sources' rings.
type Logs struct {
	rings map[string]*ring
}

func newLogs() *Logs {
	l := &Logs{rings: map[string]*ring{}}
	for _, s := range logSources {
		l.rings[s] = newRing()
	}
	return l
}

func (l *Logs) write(source, text string) { l.rings[source].write(text) }
func (l *Logs) line(source, text string)  { l.rings[source].line(text) }

// status adds a status line to source.
func (l *Logs) status(source, text string) { l.rings[source].statusLine(text) }

// sessionLine adds a whole line from debug session sess.
func (l *Logs) sessionLine(source string, sess int, text string) {
	l.rings[source].sessionLine(sess, text)
}

// cursors returns each source's next cursor, for reading only what comes
// after now.
func (l *Logs) cursors() map[string]int {
	out := map[string]int{}
	names := make([]string, 0, len(l.rings))
	for n := range l.rings {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		r := l.rings[n]
		r.mu.Lock()
		out[n] = r.first + len(r.lines)
		r.mu.Unlock()
	}
	return out
}
