package ssa

import "sync"

type jobQueue struct {
	jobs     []*funcData
	head     int
	inflight int
	sealed   bool

	cond *sync.Cond
	mu   sync.Mutex
}

func newJobQueue(capacity int) *jobQueue {
	q := &jobQueue{jobs: make([]*funcData, 0, capacity)}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (j *jobQueue) compactLocked() {
	if j.head == len(j.jobs) {
		j.jobs = j.jobs[:0]
		j.head = 0
		return
	}
	if j.head > 1024 && j.head*2 >= len(j.jobs) {
		n := copy(j.jobs, j.jobs[j.head:])
		clear(j.jobs[n:])
		j.jobs = j.jobs[:n]
		j.head = 0
	}
}

func (j *jobQueue) push(f *funcData) {
	j.mu.Lock()
	j.compactLocked()
	j.jobs = append(j.jobs, f)
	j.mu.Unlock()
	j.cond.Signal()
}

func (j *jobQueue) pushAll(f []*funcData) {
	if len(f) == 0 {
		return
	}
	j.mu.Lock()
	j.compactLocked()
	j.jobs = append(j.jobs, f...)
	j.mu.Unlock()
	if len(f) == 1 {
		j.cond.Signal()
	} else {
		j.cond.Broadcast()
	}
}

func (j *jobQueue) pop() *funcData {
	j.mu.Lock()
	defer j.mu.Unlock()
	for j.head == len(j.jobs) {
		if j.sealed && j.inflight == 0 {
			return nil
		}
		j.cond.Wait()
	}
	job := j.jobs[j.head]
	j.jobs[j.head] = nil
	j.head++
	if j.head == len(j.jobs) {
		j.jobs = j.jobs[:0]
		j.head = 0
	}
	j.inflight++
	return job
}

func (j *jobQueue) complete() {
	j.mu.Lock()
	j.inflight--
	done := j.sealed && j.inflight == 0 && j.head == len(j.jobs)
	j.mu.Unlock()
	if done {
		j.cond.Broadcast()
	}
}

func (j *jobQueue) close() {
	j.mu.Lock()
	j.sealed = true
	done := j.inflight == 0 && j.head == len(j.jobs)
	j.mu.Unlock()
	if done {
		j.cond.Broadcast()
	}
}
