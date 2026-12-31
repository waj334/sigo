package ssa

// DirectiveInfo describes one compiler directive comment, for tools such as
// IDE completion. The parser in Program (see pragmaRegex and the switch over
// the directive verb) is the authority; TestDirectiveTableMatchesParser keeps
// this table in step with it.
type DirectiveInfo struct {
	// Name is the verb: "interrupt" in //sigo:interrupt.
	Name string `json:"name"`
	// Prefixes are the accepted comment prefixes: "sigo", "go" or both.
	Prefixes []string `json:"prefixes"`
	// Syntax is the argument form after the verb, such as "<LinkName>".
	// Square brackets mark an optional argument. Empty means no arguments.
	Syntax string `json:"syntax"`
	// MinArgs and MaxArgs bound the argument count; MaxArgs -1 means any.
	MinArgs int `json:"minArgs"`
	MaxArgs int `json:"maxArgs"`
	// AppliesTo lists the declarations the directive may precede: func,
	// bodyless-func, var, go-statement or file (anywhere in the file).
	AppliesTo []string `json:"appliesTo"`
	// Doc is a one-paragraph description.
	Doc string `json:"doc"`
}

var (
	sigoAndGo = []string{"sigo", "go"}
	sigoOnly  = []string{"sigo"}
	goOnly    = []string{"go"}
)

// Directives lists the directive comments the compiler acts on.
var Directives = []DirectiveInfo{
	{
		Name: "interrupt", Prefixes: sigoAndGo, Syntax: "<VectorSymbol>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"func"},
		Doc:       "Marks the function as a hardware interrupt handler, exported under <VectorSymbol> (the vector table entry), placed in .text.interrupt and compiled without write barriers.",
	},
	{
		Name: "section", Prefixes: sigoAndGo, Syntax: "<SectionName>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"func", "var"},
		Doc:       "Places the function or global variable in a custom ELF section, such as .ramfunc or .qspi_flash.",
	},
	{
		Name: "export", Prefixes: sigoAndGo, Syntax: "[LinkName]", MinArgs: 0, MaxArgs: 1,
		AppliesTo: []string{"func", "var"},
		Doc:       "Exports the symbol with external linkage under LinkName, or under its Go name if LinkName is omitted.",
	},
	{
		Name: "extern", Prefixes: sigoAndGo, Syntax: "<LinkName>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"bodyless-func", "var"},
		Doc:       "Binds a body-less Go declaration to the external C or assembly symbol <LinkName>.",
	},
	{
		Name: "linkname", Prefixes: sigoAndGo, Syntax: "<LinkName>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"func", "var"},
		Doc:       "Emits the symbol under <LinkName> instead of its Go name.",
	},
	{
		Name: "linkage", Prefixes: sigoAndGo, Syntax: "<Linkage>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"func", "var"},
		Doc:       "Sets the symbol's linkage, such as weak, so an application or board package can override a default handler or hook.",
	},
	{
		Name: "align", Prefixes: sigoAndGo, Syntax: "<Bytes>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"var"},
		Doc:       "Sets the minimum alignment, a power of two in bytes, of a global variable, such as a DMA descriptor or vector table.",
	},
	{
		Name: "required", Prefixes: sigoAndGo, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "var"},
		Doc:       "Keeps an unreferenced symbol from being removed by dead-code elimination or linker garbage collection.",
	},
	{
		Name: "nosplit", Prefixes: sigoAndGo, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func"},
		Doc:       "Marks the function nosplit.",
	},
	{
		Name: "inline", Prefixes: sigoAndGo, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func"},
		Doc:       "Inlines the function at every call, at every optimization level. Parameters the body only reads get no stack slot.",
	},
	{
		Name: "noinline", Prefixes: sigoAndGo, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func"},
		Doc:       "Prevents the function from being inlined by either GoIR or LLVM at any optimization level.",
	},
	{
		Name: "nowritebarrier", Prefixes: sigoAndGo, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func"},
		Doc:       "Compiles the function without garbage-collector write barriers. Interrupt handlers get this automatically.",
	},
	{
		Name: "stacksize", Prefixes: sigoAndGo, Syntax: "<Bytes>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"func", "go-statement"},
		Doc:       "Overrides the goroutine or coroutine stack size, rounded up to 8 bytes, for the function or for one go statement.",
	},
	{
		Name: "textoffset", Prefixes: sigoAndGo, Syntax: "<Bytes>", MinArgs: 1, MaxArgs: 1,
		AppliesTo: []string{"file"},
		Doc:       "Offsets the image from the start of the text region, for example to leave room for a bootloader. Ignored with --no-bootloader.",
	},
	{
		Name: "define", Prefixes: sigoOnly, Syntax: "<NAME> [VALUE]", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"file"},
		Doc:       "Passes -D<NAME>[=<VALUE>] when preprocessing linker scripts and assembling .s/.S files. VALUE is the rest of the line, verbatim. target.yaml regions and linkerDefines and the -D flag override it.",
	},
	{
		Name: "clib", Prefixes: sigoOnly, Syntax: "<Lib...>", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"file"},
		Doc:       "Links the specified C library (passed as -l<Lib>, or verbatim if starting with '-') for packages importing C headers.",
	},
	{
		Name: "cflag", Prefixes: sigoOnly, Syntax: "<Flags...>", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"file"},
		Doc:       "Passes arbitrary Clang compiler flags (-I, -D, -std=..., with ${SRCDIR} expansion) when importing C headers or compiling C sources in this package.",
	},
	{
		Name: "asset", Prefixes: sigoOnly, Syntax: "<Path> [Args...]", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"var"},
		Doc:       "Runs SiGo's asset pipeline on <Path> and embeds the result in the variable.",
	},
	{
		Name: "embed", Prefixes: goOnly, Syntax: "<Patterns...>", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"var"},
		Doc:       "Embeds files matching the patterns, as in standard Go.",
	},
	{
		Name: "affine", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"type"},
		Doc:       "Marks a custom struct or type as affine (move-only): assignments and by-value calls move ownership instead of copying.",
	},
	{
		Name: "drop", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func"},
		Doc:       "Registers a pointer-receiver method (such as Free or Drop) as the deterministic drop method for its receiver type.",
	},
	{
		Name: "lifetime", Prefixes: sigoOnly, Syntax: "<Mapping> [disjoint]", MinArgs: 1, MaxArgs: -1,
		AppliesTo: []string{"func", "interface-method"},
		Doc:       "Declares which input parameter(s) each returned borrow derives from, positionally separated by commas (use | for unions, _ for non-borrow returns, and trailing disjoint for non-overlapping mutable outputs).",
	},
	{
		Name: "ro", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "interface-method"},
		Doc:       "Marks a pointer receiver or interface method receiver as read-only (&self); writes through the receiver are rejected by the borrow checker.",
	},
	{
		Name: "mut", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "interface-method"},
		Doc:       "Marks a pointer receiver or interface method receiver as exclusive mutable (&mut self).",
	},
	{
		Name: "move", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "interface-method", "closure"},
		Doc:       "Marks an interface method as consuming (self, moving the receiver) or forces a closure literal to capture referenced variables by value.",
	},
	{
		Name: "trusted", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "file"},
		Doc:       "Marks a function or file/package as trusted, permitting mem.UnsafeRaw*, unsafe, and raw MMIO inside verified wrappers.",
	},
	{
		Name: "safe", Prefixes: sigoOnly, Syntax: "", MinArgs: 0, MaxArgs: 0,
		AppliesTo: []string{"func", "file"},
		Doc:       "Opts a function or file/package into strict borrow checking and zero-implicit-GC-allocation enforcement.",
	},
}
