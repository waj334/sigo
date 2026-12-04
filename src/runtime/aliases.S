.extern runtime.headGoroutine
.extern runtime.cpus
.extern runtime._goroutineStackSize

.global sigo_headGoroutine
.global sigo_currentGoroutine
.global sigo_cpus
.global sigo_goroutineStackSize

.set sigo_headGoroutine,      runtime.headGoroutine
.set sigo_currentGoroutine,   runtime.cpus
.set sigo_cpus,               runtime.cpus
.set sigo_goroutineStackSize, runtime._goroutineStackSize
