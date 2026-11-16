FROM golang:1.23-alpine AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/neural-life ./cmd/life-engine

FROM alpine:3.21
RUN apk add --no-cache python3 && addgroup -S -g 10001 app && adduser -S -D -H -u 10001 -G app app \
    && mkdir -p /data/checkpoints && chown -R app:app /data
COPY --from=build /out/neural-life /usr/local/bin/neural-life
USER 10001:10001
EXPOSE 8080
ENV LIFE_ADDR=:8080 LIFE_CHECKPOINT_DIR=/data/checkpoints LIFE_DB_PATH=/data/neural-aquarium.sqlite
ENTRYPOINT ["/usr/local/bin/neural-life"]
