package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/localserver"
)

// firstUse makes the container a model NAME runs from, before anything
// opens it. With no container in dirs answering to name, a source that does
// -- NAME.gguf, with mmproj-NAME.gguf beside it if it has one, or a
// safetensors model NAME -- is converted into the models folder (dirs[0]) by
// `jitllm convert`, once: the next run finds the container. A container of
// an older version is upgraded in place where a migration reaches it, as
// `jitllm upgrade` does, and converted again from the GGUF beside it where
// none does. Anything else is left for the open to name.
func firstUse(dirs []string, name string, note io.Writer) error {
	p, _, err := localserver.Find(dirs, name)
	if err != nil {
		return err
	}
	if p != "" {
		return freshen(p, note)
	}
	src, mmproj := sourceOf(dirs, name)
	if src == "" {
		return nil
	}
	dst := convert.DestFor(src, dirs[0])
	fmt.Fprintf(note, "jitllm: %s is not converted yet: converting %s once, into %s\n", name, src, dst)
	if err := convertCmd(convertArgv(src, mmproj, dst)); err != nil {
		return fmt.Errorf("jitllm: converting %s on first use: %w", src, err)
	}
	return nil
}

// sourceOf is the source in dirs that name names, and the mmproj beside a
// GGUF one; "" when there is none.
func sourceOf(dirs []string, name string) (src, mmproj string) {
	if strings.Contains(strings.ToLower(name), "mmproj") {
		return "", ""
	}
	for _, d := range dirs {
		if p := filepath.Join(d, name+".gguf"); isFile(p) {
			return p, mmprojBeside(d, name)
		}
		for _, p := range []string{filepath.Join(d, name+".safetensors"), filepath.Join(d, name)} {
			if _, err := os.Stat(p); err == nil && convert.IsSafetensors(p) {
				return p, ""
			}
		}
	}
	return "", ""
}

// mmprojBeside is mmproj-STEM.gguf in dir, the file a GGUF of that stem is
// published with; "" when it is not there.
func mmprojBeside(dir, stem string) string {
	if p := filepath.Join(dir, "mmproj-"+stem+".gguf"); isFile(p) {
		return p
	}
	return ""
}

func isFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && !fi.IsDir()
}

// freshen brings the container at p to this build's version: upgraded in
// place where a migration reaches its version, else converted again from the
// GGUF beside it. A container that accepts images is converted again only
// with its mmproj beside it, never text-only. A current or newer container, or one with no
// way forward, is left as it is.
func freshen(p string, note io.Writer) error {
	v, err := jlm.ReadVersion(p)
	if err != nil || v >= jlm.Version {
		return nil
	}
	dir, file := filepath.Split(p)
	stem := localserver.Stem(file)
	src := filepath.Join(dir, stem+".gguf")
	if !isFile(src) {
		src = ""
	}
	if jlm.Upgradable(v) {
		fmt.Fprintf(note, "jitllm: %s is version %d and this build reads %d: upgrading it in place once\n", p, v, jlm.Version)
		err := upgrade(p, note)
		if err == nil || src == "" {
			return err
		}
		fmt.Fprintf(note, "jitllm: the upgrade stopped (%v)\n", err)
	}
	if src == "" {
		return nil
	}
	mmproj := mmprojBeside(dir, stem)
	if images, _, err := jlm.HasStatedRun(p); err == nil && images && mmproj == "" {
		return fmt.Errorf("jitllm: %s is version %d, which no migration brings to %d, and it reads more than "+
			"text, which %s alone does not state: convert it again with its mmproj:  jitllm convert %s MMPROJ.gguf %s",
			p, v, jlm.Version, filepath.Base(src), src, p)
	}
	fmt.Fprintf(note, "jitllm: %s is version %d and this build reads %d: converting it again from %s\n", p, v, jlm.Version, src)
	if err := convertCmd(convertArgv(src, mmproj, p)); err != nil {
		return fmt.Errorf("jitllm: converting %s again from %s: %w", p, src, err)
	}
	return nil
}

// convertArgv is `jitllm convert`'s arguments for one conversion.
func convertArgv(src, mmproj, dst string) []string {
	if mmproj == "" {
		return []string{src, dst}
	}
	return []string{src, mmproj, dst}
}

// watchWrite reports a conversion's write of dst on stderr every few seconds
// until the returned stop is called: the bytes of the container on the disk
// against its size, which the writer fixes before the first tensor.
func watchWrite(dst string) (stop func()) {
	quit, done := make(chan struct{}), make(chan struct{})
	go func() {
		reportWrite(os.Stderr, dst, 5*time.Second, quit)
		close(done)
	}()
	return func() {
		close(quit)
		<-done
	}
}

func reportWrite(w io.Writer, dst string, every time.Duration, quit <-chan struct{}) {
	t0 := time.Now()
	tick := time.NewTicker(every)
	defer tick.Stop()
	for {
		select {
		case <-quit:
			return
		case <-tick.C:
		}
		el := time.Since(t0).Round(time.Second)
		n, size, ok := jlm.Written(dst)
		if !ok || size <= 0 {
			fmt.Fprintf(w, "convert  reading the source, %s\n", el)
			continue
		}
		n = min(n, size)
		fmt.Fprintf(w, "write    %.2f of %.2f GiB (%.0f%%), %s\n",
			float64(n)/(1<<30), float64(size)/(1<<30), 100*float64(n)/float64(size), el)
	}
}
