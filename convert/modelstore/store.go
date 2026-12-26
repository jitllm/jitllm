// Package modelstore reads a manifest-and-blobs model store -- a directory
// of manifests/<registry>/<namespace>/<model>/<tag> files naming
// content-addressed layers under blobs/ -- and imports a tag's model through
// the converter into a models folder: its GGUF and projector converted, its
// parameters stated as the container's draw and stop pieces, and the rest
// named as not carried.
package modelstore

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

type storeError string

func (e storeError) Error() string { return string(e) }

// ErrNotFound is a name no store holds a manifest for.
const ErrNotFound storeError = "modelstore: not found"

// defaultNamespace is the namespace a bare model name is in.
const defaultNamespace = "library"

// Ref is a model's name: registry host ("" for whichever registry holds
// it), namespace, model and tag.
type Ref struct {
	Host, Namespace, Model, Tag string
}

// namePart is one component of a name: no separators, not . or ..
func namePart() *regexp.Regexp { return regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._-]*$`) }

// ParseRef reads "model", "model:tag", "namespace/model:tag" or
// "host/namespace/model:tag"; the tag defaults to latest.
func ParseRef(name string) (Ref, error) {
	r := Ref{Namespace: defaultNamespace, Tag: "latest"}
	path := strings.TrimSpace(name)
	if i := strings.LastIndex(path, ":"); i > strings.LastIndex(path, "/") {
		path, r.Tag = path[:i], path[i+1:]
	}
	parts := strings.Split(path, "/")
	switch len(parts) {
	case 1:
		r.Model = parts[0]
	case 2:
		r.Namespace, r.Model = parts[0], parts[1]
	case 3:
		r.Host, r.Namespace, r.Model = parts[0], parts[1], parts[2]
	default:
		return r, fmt.Errorf("modelstore: %q is not model[:tag], namespace/model[:tag] or host/namespace/model[:tag]", name)
	}
	for _, p := range []string{r.Host, r.Namespace, r.Model, r.Tag} {
		if p != "" && !namePart().MatchString(p) {
			return r, fmt.Errorf("modelstore: %q: %q is not a name part", name, p)
		}
	}
	if r.Model == "" || r.Tag == "" {
		return r, fmt.Errorf("modelstore: %q names no model", name)
	}
	return r, nil
}

// String is the shortest name for r: the namespace when it is not the
// default one, the host when one was named.
func (r Ref) String() string {
	s := r.Model + ":" + r.Tag
	if r.Namespace != defaultNamespace || r.Host != "" {
		s = r.Namespace + "/" + s
	}
	if r.Host != "" {
		s = r.Host + "/" + s
	}
	return s
}

// Layer is one manifest entry: a blob by digest, of a media type.
type Layer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
}

// Kind is what a layer holds: the last element of its media type after
// ".image." (model, projector, template, params, system, license, adapter,
// messages), or the media type whole.
func (l Layer) Kind() string {
	if _, k, ok := strings.Cut(l.MediaType, ".image."); ok {
		return k
	}
	return l.MediaType
}

// Model is one tag's manifest.
type Model struct {
	Ref      Ref
	Store    string
	Manifest string
	Layers   []Layer
}

// Find is the manifest name names in the first store that holds it. A name
// with no registry host is looked up under every registry a store holds,
// and refused when two hold it.
func Find(stores []string, name string) (*Model, error) {
	r, err := ParseRef(name)
	if err != nil {
		return nil, err
	}
	for _, st := range stores {
		host := r.Host
		if host == "" {
			host = "*"
		}
		rel := filepath.Join("manifests", host, r.Namespace, r.Model, r.Tag)
		if !filepath.IsLocal(rel) {
			return nil, fmt.Errorf("modelstore: %q leaves the store", name)
		}
		var paths []string
		if r.Host != "" {
			p := filepath.Join(st, rel)
			if _, err := os.Stat(p); err == nil {
				paths = append(paths, p)
			}
		} else {
			paths, err = filepath.Glob(filepath.Join(st, rel))
			if err != nil {
				return nil, err
			}
		}
		switch len(paths) {
		case 0:
			continue
		case 1:
		default:
			var hosts []string
			for _, p := range paths {
				hosts = append(hosts, hostOf(p))
			}
			return nil, fmt.Errorf("modelstore: %s: registries %s in %s each hold it; name one as host/%s/%s:%s",
				name, strings.Join(hosts, ", "), st, r.Namespace, r.Model, r.Tag)
		}
		m := &Model{Ref: r, Store: st, Manifest: paths[0]}
		m.Ref.Host = hostOf(paths[0])
		b, err := os.ReadFile(paths[0])
		if err != nil {
			return nil, err
		}
		var mf findMf
		if err := json.Unmarshal(b, &mf); err != nil {
			return nil, fmt.Errorf("modelstore: manifest %s: %w", paths[0], err)
		}
		m.Layers = mf.Layers
		return m, nil
	}
	return nil, fmt.Errorf("%w: no store of %s holds a manifest for %s", ErrNotFound, strings.Join(stores, ", "), name)
}

type findMf struct {
	Layers []Layer `json:"layers"`
}

// hostOf is the registry host a manifest's path is under:
// manifests/<host>/<namespace>/<model>/<tag>.
func hostOf(manifest string) string {
	return filepath.Base(filepath.Dir(filepath.Dir(filepath.Dir(manifest))))
}

// List is every name the stores hold, each as Ref.String gives it with the
// registry host dropped, in order, the first store's first.
func List(stores []string) ([]Ref, error) {
	var out []Ref
	seen := map[string]bool{}
	for _, st := range stores {
		paths, err := filepath.Glob(filepath.Join(st, "manifests", "*", "*", "*", "*"))
		if err != nil {
			return nil, err
		}
		slices.Sort(paths)
		for _, p := range paths {
			if fi, err := os.Stat(p); err != nil || fi.IsDir() {
				continue
			}
			tag := filepath.Base(p)
			model := filepath.Base(filepath.Dir(p))
			ns := filepath.Base(filepath.Dir(filepath.Dir(p)))
			r := Ref{Namespace: ns, Model: model, Tag: tag}
			if !seen[r.String()] {
				seen[r.String()] = true
				out = append(out, r)
			}
		}
	}
	return out, nil
}

// digest is a layer's sha256 digest as the blob's file names it.
func digest() *regexp.Regexp { return regexp.MustCompile(`^sha256:([0-9a-f]{64})$`) }

// Blob is l's file: blobs/sha256-<hex>, or the older blobs/sha256:<hex>. A
// blob missing, or of another size than the manifest states, is refused
// naming its digest.
func (m *Model) Blob(l Layer) (string, error) {
	d := digest().FindStringSubmatch(l.Digest)
	if d == nil {
		return "", fmt.Errorf("modelstore: %s: layer %s has digest %q, not sha256:<64 hex>", m.Manifest, l.Kind(), l.Digest)
	}
	for _, name := range []string{"sha256-" + d[1], "sha256:" + d[1]} {
		p := filepath.Join(m.Store, "blobs", name)
		fi, err := os.Stat(p)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		if fi.Size() != l.Size {
			return "", fmt.Errorf("modelstore: %s: blob %s of the %s layer is %d bytes and the manifest states %d",
				m.Ref, l.Digest, l.Kind(), fi.Size(), l.Size)
		}
		return p, nil
	}
	return "", fmt.Errorf("modelstore: %s: blob %s of the %s layer is missing from %s",
		m.Ref, l.Digest, l.Kind(), filepath.Join(m.Store, "blobs"))
}

// layers is m's layers of kind.
func (m *Model) layers(kind string) []Layer {
	var out []Layer
	for _, l := range m.Layers {
		if l.Kind() == kind {
			out = append(out, l)
		}
	}
	return out
}

// text is the content of m's one layer of kind, "" with none.
func (m *Model) text(kind string) (string, error) {
	ls := m.layers(kind)
	if len(ls) == 0 {
		return "", nil
	}
	if ls[0].Size > 1<<24 {
		return "", fmt.Errorf("modelstore: %s: the %s layer is %d bytes, over 16 MiB", m.Ref, kind, ls[0].Size)
	}
	p, err := m.Blob(ls[0])
	if err != nil {
		return "", err
	}
	b, err := os.ReadFile(p)
	return string(b), err
}
