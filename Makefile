.PHONY: test build run clean

BIN := bin/neural-life

test:
	go test ./...

build:
	mkdir -p bin
	CGO_ENABLED=0 go build -trimpath -o $(BIN) ./cmd/life-engine

run: build
	LIFE_ADDR=:8080 LIFE_CHECKPOINT_DIR=./checkpoints ./$(BIN)

clean:
	rm -rf bin
