// Package cpudev is the CPU as a device the engine places blocks on, beside
// the cards' (engine/device/gpu): the forms it composes for a placement,
// the host's history pages (View, Pages, Arena: the CPU device's memory, which
// a session's history holds its positions in), the block runner, recurrent
// state, the head and the tower. The machine beneath it -- the target, executable memory,
// the trampolines and the worker pool -- is package cpu.
package cpudev
