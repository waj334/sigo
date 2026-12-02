module pkg.si-go.dev/sigo

go 1.26.0

require (
	github.com/spf13/cobra v1.10.2
	golang.org/x/exp v0.0.0-20261201173642-769317750722
	golang.org/x/mod v0.43.0
	golang.org/x/tools v0.53.1-0.20261126161324-9b1bd87ef490
	gopkg.in/yaml.v3 v3.0.1
	pkg.si-go.dev/go-mlir v0.0.0-20261202222731-bb95b23d1d82
)

require (
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/spf13/pflag v1.1.0 // indirect
	golang.org/x/sync v0.25.0 // indirect
)

ignore (
	./bin
	./build
	./dist
	./root
	./skills
	./src
	./sysroots
	./temp
	./thirdparty
)
