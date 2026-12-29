package server

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"connectrpc.com/connect"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// ModelService implements jitllm.v1.ModelService.
type ModelService struct{ E *Engine }

// ListModels lists the loaded models and, unless LoadedOnly is set, the model
// files in the directory, each container checked by opening it.
func (s *ModelService) ListModels(ctx context.Context, req *connect.Request[v1.ListModelsRequest]) (*connect.Response[v1.ListModelsResponse], error) {
	out := &v1.ListModelsResponse{}
	for _, lm := range s.E.Models() {
		out.Loaded = append(out.Loaded, s.E.pbModelInfo(lm))
	}
	if !req.Msg.LoadedOnly {
		files, dir, err := s.E.ScanModels(req.Msg.Directory)
		if err != nil && !os.IsNotExist(err) {
			return nil, connectErr(err)
		}
		out.Directory = dir
		for _, f := range files {
			mf := pbModelFile(f)
			if f.IsContainer {
				d := s.E.details.get(f.Path, probeContainer)
				mf.ContainerVersion = d.version
				mf.ContextLength = d.ctx
				mf.Capabilities = d.caps
				mf.ConvertCommand = d.convert
			}
			out.Files = append(out.Files, mf)
		}
	}
	return connect.NewResponse(out), nil
}

// details is what opening a container shows a listing. jlm.Open refuses any
// version but this build's, so a successful open proves the version; a
// container that fails is still listed, with the re-convert fix.
type details struct {
	version uint32
	ctx     int32
	caps    []string
	convert string
	// What the /api routes show of a model besides: its weights' type and
	// count, its widths, its default chat template and its stated draw.
	quant      string
	params     uint64
	embd       int
	blocks     int
	vocab      int
	template   string
	generation *jlm.Generation
}

func probeContainer(path string) details {
	h, err := jlm.Open(path)
	if err != nil {
		return details{convert: fmt.Sprintf("jitllm convert <source> %s   # %v", path, err)}
	}
	defer h.Close()
	d := details{version: uint32(jlm.Version)}
	if c := h.Config(); c != nil {
		chat := false
		var thinking, effort bool
		if v := h.Vocab(); v != nil {
			var src string
			if src, chat = v.Template(""); chat {
				thinking, effort = model.TemplateThinking(src)
			}
		}
		d.ctx = int32(c.NCtx)
		d.caps = modelCapabilities(chat, h.RunBlocks() > 0, c.Flags.Pooling() != jlm.PoolNone, c.Flags.Has(jlm.FlagNonCausal), thinking, effort)
		d.embd, d.blocks, d.vocab, d.generation = int(c.NEmbd), int(c.NLayer), int(c.NVocab), c.Generation
	}
	if v := h.Vocab(); v != nil {
		d.template, _ = v.Template("")
	}
	d.quant, d.params = jlm.QuantName(h.Entries()), jlm.Parameters(h.Entries())
	return d
}

// detailsCache remembers each container's details by path, size and
// modification time, so a listing re-reads only files that changed. A
// directory listing stays per call. The probe runs outside the lock, so a
// slow file does not hold up a listing of the others; two racing calls may
// both probe one file, and the last write wins with an identical value.
type detailsCache struct {
	mu sync.Mutex
	m  map[string]cachedDetails
}

type cachedDetails struct {
	size  int64
	mtime time.Time
	d     details
}

func (c *detailsCache) get(path string, probe func(string) details) details {
	fi, err := os.Stat(path)
	if err != nil {
		return probe(path)
	}
	c.mu.Lock()
	e, ok := c.m[path]
	c.mu.Unlock()
	if ok && e.size == fi.Size() && e.mtime.Equal(fi.ModTime()) {
		return e.d
	}
	d := probe(path)
	c.mu.Lock()
	if c.m == nil {
		c.m = map[string]cachedDetails{}
	}
	c.m[path] = cachedDetails{fi.Size(), fi.ModTime(), d}
	c.mu.Unlock()
	return d
}

// modelCapabilities names what a model can be asked to do, from what its
// container states (ModelInfo.capabilities). A name is added, never renamed.
// An encoder has no decoder session, so embeddings is all it offers; a
// decoder can complete, and chat, tools and json_schema ride on the same
// generate path, with chat needing the container's template. thinking and
// effort are the thinking variables the template reads
// (model.TemplateThinking).
func modelCapabilities(chat, vision, pooled, encoder, thinking, effort bool) []string {
	var out []string
	if !encoder {
		out = append(out, "completion", "json_schema", "logprobs")
		if chat {
			out = append(out, "chat", "tools")
			if thinking {
				out = append(out, "thinking")
			}
			if effort {
				out = append(out, "reasoning_effort")
			}
		}
		if vision {
			out = append(out, "vision")
		}
	}
	if pooled {
		out = append(out, "embeddings")
	}
	return out
}

func pbModelFile(f ModelFileInfo) *v1.ModelFile {
	return &v1.ModelFile{
		Path:           f.Path,
		Name:           f.Name,
		Size:           pbBytes(f.Size),
		IsContainer:    f.IsContainer,
		ConvertCommand: f.ConvertCommand,
		Aliases:        f.Aliases,
		Disabled:       f.Disabled,
		ModelId:        f.ModelID,
	}
}

// SetModelOptions sets a container's aliases and whether it loads on demand.
func (s *ModelService) SetModelOptions(ctx context.Context, req *connect.Request[v1.SetModelOptionsRequest]) (*connect.Response[v1.SetModelOptionsResponse], error) {
	m := req.Msg
	if m.Name == "" {
		return nil, invalid("set model options: name is required")
	}
	f, err := s.E.SetModelOptions(m.Name, m.AddAliases, m.RemoveAliases, m.Enabled)
	if err != nil {
		return nil, connectErr(err)
	}
	return connect.NewResponse(&v1.SetModelOptionsResponse{File: pbModelFile(f)}), nil
}

// GetModel describes one loaded model.
func (s *ModelService) GetModel(ctx context.Context, req *connect.Request[v1.GetModelRequest]) (*connect.Response[v1.GetModelResponse], error) {
	lm, err := s.E.Model(req.Msg.ModelId)
	if err != nil {
		return nil, connectErr(err)
	}
	return connect.NewResponse(&v1.GetModelResponse{Model: s.E.pbModelInfo(lm)}), nil
}

// LoadModel opens a container and places it as the request asks, reporting how
// long the load took.
func (s *ModelService) LoadModel(ctx context.Context, req *connect.Request[v1.LoadModelRequest]) (*connect.Response[v1.LoadModelResponse], error) {
	m := req.Msg
	if m.Path == "" {
		return nil, invalid("load: path is required")
	}
	budget := m.PageBudgetBytes
	if p := m.PageBudgetPercent; p != 0 {
		if budget != 0 {
			return nil, invalid("load: page_budget_bytes and page_budget_percent both name the budget; pass one")
		}
		var err error
		if budget, err = hostPercent("load: page_budget_percent", p); err != nil {
			return nil, err
		}
	}
	o := LoadOptions{
		Path:            m.Path,
		ModelID:         m.ModelId,
		PageBudgetBytes: budget,
		DeviceIDs:       m.DeviceIds,
		MaxDeviceBlocks: -1,
		Keep:            m.Keep,
	}
	if m.MaxDeviceBlocks != nil {
		o.MaxDeviceBlocks = int(*m.MaxDeviceBlocks)
	}
	if m.KvF16 != nil {
		v := *m.KvF16
		o.KVF16 = &v
	}
	start := time.Now()
	lm, err := s.E.LoadModel(o)
	if err != nil {
		return nil, connectErr(err)
	}
	return connect.NewResponse(&v1.LoadModelResponse{
		Model:      s.E.pbModelInfo(lm),
		LoadMillis: millis(time.Since(start)),
	}), nil
}

// UnloadModel closes a model and reports how many sessions it closed: a
// model with open sessions is refused unless Force is set.
func (s *ModelService) UnloadModel(ctx context.Context, req *connect.Request[v1.UnloadModelRequest]) (*connect.Response[v1.UnloadModelResponse], error) {
	n, err := s.E.UnloadModel(req.Msg.ModelId, req.Msg.Force)
	if err != nil {
		return nil, connectErr(err)
	}
	return connect.NewResponse(&v1.UnloadModelResponse{SessionsClosed: int32(n)}), nil
}

// Convert streams a GGUF -> .jlm conversion. convert.FromGGUFs reports no
// progress, so the stream carries the phases the server knows (started,
// writing, done) and a fraction that is only ever 0 or 1.
func (s *ModelService) Convert(ctx context.Context, req *connect.Request[v1.ConvertRequest], st *connect.ServerStream[v1.ConvertResponse]) error {
	m := req.Msg
	if m.SourcePath == "" {
		return invalid("convert: source_path is required")
	}
	src := s.E.ResolvePath(m.SourcePath)
	if _, err := os.Stat(src); err != nil {
		return connectErr(err)
	}
	dst := m.OutputPath
	if dst == "" {
		dst = convert.DestFor(src, filepath.Dir(src))
	} else {
		dst = s.E.ResolvePath(dst)
	}
	if !m.Overwrite {
		if _, err := os.Stat(dst); err == nil {
			return connect.NewError(connect.CodeAlreadyExists,
				fmt.Errorf("convert: %s already exists; set overwrite to replace it", dst))
		}
	}
	mmproj := ""
	if m.MmprojPath != "" {
		mmproj = s.E.ResolvePath(m.MmprojPath)
	}

	if err := st.Send(&v1.ConvertResponse{
		Phase:      "started",
		Detail:     fmt.Sprintf("%s -> %s", src, dst),
		OutputPath: dst,
	}); err != nil {
		return err
	}

	type result struct {
		h   *jlm.Header
		err error
	}
	done := make(chan result, 1)
	go func() {
		fp := jlm.Fingerprint{Writer: jlm.WriterID()}
		var h *jlm.Header
		var err error
		if convert.IsSafetensors(src) {
			if mmproj != "" {
				err = fmt.Errorf("convert: an mmproj second file is a GGUF-only contract")
			} else {
				h, err = convert.FromSafetensors(src, dst, fp)
			}
		} else {
			h, err = convert.FromGGUFs(src, mmproj, dst, fp)
		}
		done <- result{h, err}
	}()

	// A heartbeat, so a client on a 46 GiB model can tell a live conversion
	// from a dead connection. It carries no fraction because there is none.
	tick := time.NewTicker(5 * time.Second)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			// Giving up on the stream does not cancel the conversion:
			// FromGGUFs takes no context, so the goroutine finishes its
			// write-beside-and-rename on its own.
			return ctx.Err()
		case <-tick.C:
			if err := st.Send(&v1.ConvertResponse{Phase: "writing", OutputPath: dst}); err != nil {
				return err
			}
		case r := <-done:
			if r.err != nil {
				return connectErr(r.err)
			}
			var size uint64
			if fi, err := os.Stat(dst); err == nil {
				size = uint64(fi.Size())
			}
			return st.Send(&v1.ConvertResponse{
				Phase:      "done",
				Fraction:   1,
				Done:       true,
				OutputPath: dst,
				OutputSize: pbBytes(size),
				Detail: fmt.Sprintf("container v%d, %d block(s), page %s",
					jlm.Version, r.h.NBlocks+r.h.NRunBlocks, humanBytes(max(r.h.PageSize, r.h.RunPageSize))),
			})
		}
	}
}

// Tokenize encodes text with the model's tokenizer and returns the ids with
// each one's piece. A control token written in the text is matched as itself
// (EncodeSpecial), as the /tokenize route reads its content: a rendered chat
// template tokenizes as the ids ApplyChatTemplate returns.
func (s *ModelService) Tokenize(ctx context.Context, req *connect.Request[v1.TokenizeRequest]) (*connect.Response[v1.TokenizeResponse], error) {
	lm, err := s.E.Model(req.Msg.ModelId)
	if err != nil {
		return nil, connectErr(err)
	}
	if lm.m.Vocab == nil {
		return nil, connectErr(fmt.Errorf("server: model %q has no tokenizer: %v", lm.id, lm.m.TokErr))
	}
	ids := lm.m.Vocab.EncodeSpecial(req.Msg.Text, req.Msg.AddSpecial)
	pieces := make([]string, len(ids))
	for i, id := range ids {
		pieces[i] = lm.m.Vocab.Text(id)
	}
	return connect.NewResponse(&v1.TokenizeResponse{TokenIds: ids, Pieces: pieces}), nil
}

// Detokenize decodes token ids to text, as a generate's stream decodes them.
func (s *ModelService) Detokenize(ctx context.Context, req *connect.Request[v1.DetokenizeRequest]) (*connect.Response[v1.DetokenizeResponse], error) {
	lm, err := s.E.Model(req.Msg.ModelId)
	if err != nil {
		return nil, connectErr(err)
	}
	if lm.m.Vocab == nil {
		return nil, connectErr(fmt.Errorf("server: model %q has no tokenizer: %v", lm.id, lm.m.TokErr))
	}
	return connect.NewResponse(&v1.DetokenizeResponse{
		Text: lm.m.Vocab.DecodeChat(req.Msg.TokenIds),
	}), nil
}

// ApplyChatTemplate renders messages through the model's chat template and
// returns the prompt text and its token ids. A model with no template is
// refused rather than run as a raw completion.
func (s *ModelService) ApplyChatTemplate(ctx context.Context, req *connect.Request[v1.ApplyChatTemplateRequest]) (*connect.Response[v1.ApplyChatTemplateResponse], error) {
	lm, err := s.E.Model(req.Msg.ModelId)
	if err != nil {
		return nil, connectErr(err)
	}
	if !lm.m.ChatCapable() {
		// Refused rather than run as a raw completion, which would answer
		// fluently and be a different thing from a chat turn.
		return nil, connect.NewError(connect.CodeFailedPrecondition,
			fmt.Errorf("model %q carries no chat template", lm.id))
	}
	msgs := make([]model.ChatMessage, 0, len(req.Msg.Messages))
	for i, m := range req.Msg.Messages {
		if len(m.Images) > 0 {
			// A picture is rows of the prompt, not token ids: there is no
			// text or id list to return for it.
			return nil, connect.NewError(connect.CodeInvalidArgument,
				fmt.Errorf("messages[%d] carries a picture, which ApplyChatTemplate does not render; "+
					"Generate takes it", i))
		}
		msgs = append(msgs, model.ChatMessage{Role: m.Role, Content: m.Content})
	}
	vars, err := wireVars(req.Msg.GetTemplateVars(), req.Msg.GetThink())
	if err != nil {
		return nil, connectErr(err)
	}
	prompt, err := lm.m.ChatPrompt(msgs, model.ChatOptions{Vars: vars, AddGenerationPrompt: req.Msg.AddGenerationPrompt})
	if err != nil {
		return nil, connectErr(chatErr(err))
	}
	ids, err := lm.m.ChatIDs(msgs, model.ChatOptions{Vars: vars, AddGenerationPrompt: req.Msg.AddGenerationPrompt})
	if err != nil {
		return nil, connectErr(err)
	}
	return connect.NewResponse(&v1.ApplyChatTemplateResponse{Prompt: prompt, TokenIds: ids}), nil
}
