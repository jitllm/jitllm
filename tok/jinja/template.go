package jinja

import (
	"fmt"
	"strings"
)

// Template is a compiled Jinja template ready for rendering.
type Template struct {
	nodes    []node
	src      string
	builtins *scope
}

// Compile parses a Jinja template source string and returns a compiled
// template that can be rendered multiple times with different data.
func Compile(source string) (*Template, error) {
	segs, err := scan(source)
	if err != nil {
		return nil, fmt.Errorf("jinja scan: %w", err)
	}

	nodes, err := parseTemplate(segs)
	if err != nil {
		return nil, fmt.Errorf("jinja parse: %w", err)
	}

	return &Template{nodes: nodes, src: source, builtins: newBuiltins()}, nil
}

// Render executes the template with the provided data and returns the
// rendered string. Each call creates an isolated scope so templates are
// safe to render concurrently after compilation.
func (t *Template) Render(data map[string]any) (string, error) {
	// Convert Go data to Value types.
	vals := make(map[string]Value, len(data))
	for k, v := range data {
		vals[k] = FromGoValue(v)
	}

	return render(t.nodes, t.builtins, vals)
}

// Expr is a compiled Jinja expression: what a model's statement computes, a
// value rather than text.
type Expr struct {
	ex       expr
	src      string
	builtins *scope
}

// CompileExpr parses one Jinja expression.
func CompileExpr(source string) (*Expr, error) {
	ex, err := parseExpr(source)
	if err != nil {
		return nil, fmt.Errorf("jinja expression %q: %w", source, err)
	}
	return &Expr{ex: ex, src: source, builtins: newBuiltins()}, nil
}

// Names are the variables the expression reads, each once: a caller that
// knows its variables refuses a name it does not hold rather than reading it
// as undefined.
func (x *Expr) Names() []string {
	var n names
	n.expr(x.ex)
	return n.out
}

// Names are the variables the template reads anywhere, each once, in the
// order first read. A name the template binds itself (a loop variable, a set
// target, a macro parameter) is listed where it is read too: the list answers
// whether a template reads a variable, not which ones a caller must supply.
func (t *Template) Names() []string {
	var n names
	n.nodes(t.nodes)
	return n.out
}

type names struct {
	out  []string
	seen map[string]bool
}

func (n *names) add(s string) {
	if n.seen == nil {
		n.seen = map[string]bool{}
	}
	if !n.seen[s] {
		n.seen[s] = true
		n.out = append(n.out, s)
	}
}

func (n *names) nodes(ns []node) {
	for _, x := range ns {
		switch x := x.(type) {
		case *outputNode:
			n.expr(x.expression)
		case *ifNode:
			for _, b := range x.branches {
				n.expr(b.condition)
				n.nodes(b.body)
			}
		case *forNode:
			n.expr(x.iter)
			n.expr(x.filterExpr)
			n.nodes(x.body)
			n.nodes(x.elseBody)
		case *setNode:
			n.expr(x.value)
		case *setBlockNode:
			n.nodes(x.body)
		case *macroNode:
			for _, p := range x.params {
				n.expr(p.defaultVal)
			}
			n.nodes(x.body)
		case *callNode:
			n.expr(x.expr)
			n.nodes(x.body)
		case *filterBlockNode:
			n.expr(x.filter)
			n.nodes(x.body)
		}
	}
}

func (n *names) expr(ex expr) {
	switch x := ex.(type) {
	case *nameExpr:
		n.add(x.name)
	case *attrExpr:
		n.expr(x.obj)
	case *itemExpr:
		n.expr(x.obj)
		n.expr(x.key)
	case *sliceExpr:
		for _, e := range []expr{x.obj, x.start, x.stop, x.step} {
			n.expr(e)
		}
	case *unaryExpr:
		n.expr(x.operand)
	case *binExpr:
		n.expr(x.left)
		n.expr(x.right)
	case *condExpr:
		n.expr(x.trueExpr)
		n.expr(x.condition)
		n.expr(x.falseExpr)
	case *callExpr:
		n.expr(x.fn)
		for _, a := range x.args {
			n.expr(a)
		}
		for _, k := range x.kwargs {
			n.expr(k.value)
		}
	case *filterExpr:
		n.expr(x.expr)
		for _, a := range x.args {
			n.expr(a)
		}
		for _, k := range x.kwargs {
			n.expr(k.value)
		}
	case *testExpr:
		n.expr(x.expr)
		for _, a := range x.args {
			n.expr(a)
		}
	case *starExpr:
		n.expr(x.x)
	case *listExpr:
		for _, a := range x.items {
			n.expr(a)
		}
	case *dictExpr:
		for _, p := range x.pairs {
			n.expr(p.key)
			n.expr(p.value)
		}
	}
}

// Eval is the expression's value over vars, in at most steps steps.
func (x *Expr) Eval(vars map[string]Value, steps int) (Value, error) {
	e := evaluator{builtins: x.builtins, steps: &steps}
	e.scope = newScope(e.builtins)
	for k, v := range vars {
		e.scope.set(k, v)
	}
	v, err := e.evalExpr(x.ex)
	if err != nil {
		return Undefined(), fmt.Errorf("jinja expression %q: %w", x.src, err)
	}
	return v, nil
}

// =============================================================================

// render executes the AST with the given data and returns the result.
func render(nodes []node, builtins *scope, data map[string]Value) (string, error) {
	steps := MaxSteps
	e := evaluator{
		output: strings.Builder{},
		steps:  &steps,
	}

	// The template's builtins scope is only read after Compile (lookupFilter,
	// chained get() through parent links, passed to nested evaluators), so
	// sharing it across renders is safe and avoids cloning the entries per
	// render.
	e.builtins = builtins

	// Create user data scope on top of builtins.
	e.scope = newScope(e.builtins)
	for k, v := range data {
		e.scope.set(k, v)
	}

	if err := e.execNodes(nodes); err != nil {
		return "", err
	}

	return e.output.String(), nil
}
