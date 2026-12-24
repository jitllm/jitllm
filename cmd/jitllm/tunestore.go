package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/engine/tune"
)

// tuneDir is the directory JITLLM_TUNE_STORE names for the tune store, ""
// for none: "off" keeps nothing, measures nothing and prices every device
// from the hardware table; unset, jitllm under the user's cache directory.
func tuneDir() string {
	dir := os.Getenv("JITLLM_TUNE_STORE")
	switch dir {
	case "off":
		return ""
	case "":
		c, err := os.UserCacheDir()
		if err != nil {
			return ""
		}
		return filepath.Join(c, "jitllm")
	}
	return dir
}

// tuneStore is the tune store tuneDir names, nil for none: what jitllm
// measures and tunes on this machine, kept for the next start
// (engine.WithTuneStore, gpu.WithTuneStore).
func tuneStore() *tune.Store {
	dir := tuneDir()
	if dir == "" {
		return nil
	}
	s, err := tune.Open(dir, tune.WithLog(os.Stderr))
	if err != nil {
		fmt.Fprintf(os.Stderr, "jitllm: the tune store in %s: %v; nothing is kept\n", dir, err)
		return nil
	}
	return s
}

// probeCmd measures this machine into the tune store again: the host CPU,
// then every device each backend opens, the cards at once, each whatever
// the store held of it. It prints each profile's memory rate, launch and
// where it came from, and under it the figures its runtime states none of
// and a derivation stands in for (tune.Store.Unstated).
func probeCmd(args []string) error {
	fs := flag.NewFlagSet("probe", flag.ExitOnError)
	host := fs.Bool("host", true, "measure the host CPU")
	cards := fs.Bool("cards", true, "measure every card")
	fs.Parse(args)
	s := tuneStore()
	if s == nil {
		return fmt.Errorf("jitllm probe: no tune store (JITLLM_TUNE_STORE=off)")
	}
	var t *cpu.Target
	if *host {
		t = cpu.New()
	}
	var devs []backend.Device
	if *cards {
		for _, d := range backend.Open() {
			if _, ok := probe.Timer(d); ok {
				devs = append(devs, d)
				continue
			}
			d.Close()
		}
	}
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	err := s.Measure(t, devs, true)
	if *host {
		if p, ok := s.Host(t); ok {
			fmt.Printf("%-8s %-44s %8.1f GB/s  launch %.3g s\n", "cpu", p.Name, p.Device.Bandwidth/1e9, p.Device.Launch)
		}
	}
	sort.SliceStable(devs, func(i, j int) bool { return devs[i].API() < devs[j].API() })
	for _, d := range devs {
		p, ok := s.Card(d)
		if !ok {
			continue
		}
		fmt.Printf("%-8s %-44s %8.1f GB/s  launch %.3g s  %s\n", d.API(), d.Name(),
			p.Device.Bandwidth/1e9, p.Device.Launch, p.Source)
		if un := s.Unstated(d); len(un) > 0 {
			fmt.Printf("%-8s %-44s its runtime states no %s\n", "", "", strings.Join(un, ", and no "))
		}
	}
	fmt.Println("saved to", s.Where())
	return err
}
