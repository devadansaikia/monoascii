CC       := gcc
PORTABLE ?= 0
NATIVE   ?= 0
ifeq ($(NATIVE),1)
SIMD_FLAGS := -march=native
else
SIMD_FLAGS :=
endif
HAS_FC   := $(shell pkg-config --exists fontconfig 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_FC),1)
FC_CFLAGS := -DMA_HAS_FONTCONFIG=1 $(shell pkg-config --cflags fontconfig)
FC_LIBS   := $(shell pkg-config --libs fontconfig)
else
FC_CFLAGS :=
FC_LIBS   :=
endif
UNAME_S  := $(shell uname -s)
FEAT_DEF := -D_POSIX_C_SOURCE=200809L
ifeq ($(UNAME_S),Darwin)
FEAT_DEF += -D_DARWIN_C_SOURCE
endif
CFLAGS   := -std=c99 -O3 -ftree-vectorize -fno-math-errno -ffp-contract=fast $(SIMD_FLAGS) -Wall -Wextra -Werror -Wpedantic $(FEAT_DEF) $(FC_CFLAGS)
INCLUDES := -Iinclude $(shell pkg-config --cflags freetype2 libpng libjpeg libwebp)
LIBS     := $(shell pkg-config --libs freetype2 libpng libjpeg libwebp) $(FC_LIBS) -lz -lm -lpthread

SRCS     := src/image_io.c src/font.c src/preprocess.c src/engine.c src/palette.c src/workers.c src/video.c
OBJS     := $(patsubst src/%.c,build/%.o,$(SRCS))
MAIN_OBJ := build/main.o
BIN      := build/monoascii
TEST_BIN := build/test_unit
LIB      := libmonoascii.a

PREFIX   ?= $(HOME)/.local

.PHONY: all lib clean test asan install uninstall

all: $(BIN)

lib: $(LIB)

$(LIB): $(OBJS)
	ar rcs $@ $(OBJS)

build/%.o: src/%.c include/monoascii.h include/ma_internal.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BIN): $(OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $(OBJS) $(MAIN_OBJ) -o $@ $(LIBS)

test: $(OBJS) tests/test_unit.c include/monoascii.h include/ma_internal.h
	@mkdir -p build
	$(CC) -std=c99 -O2 -g -Wall -Wextra -Werror $(FEAT_DEF) $(FC_CFLAGS) $(INCLUDES) \
		$(SRCS) tests/test_unit.c -o $(TEST_BIN) $(LIBS)
	./$(TEST_BIN)

asan: $(SRCS) tests/test_unit.c include/monoascii.h include/ma_internal.h
	@mkdir -p build
	$(CC) -std=c99 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
		-Wall -Wextra -Werror $(FEAT_DEF) $(FC_CFLAGS) $(INCLUDES) \
		$(SRCS) tests/test_unit.c -o build/test_asan $(LIBS)
	LSAN_OPTIONS="suppressions=tests/lsan.supp$${LSAN_OPTIONS:+:$$LSAN_OPTIONS}" ./build/test_asan

install: $(BIN)
	install -d $(PREFIX)/bin
	install -m 0755 $(BIN) $(PREFIX)/bin/monoascii
	install -d $(PREFIX)/share/icons/hicolor/scalable/apps $(PREFIX)/share/applications
	install -m 0644 assets/icon.svg $(PREFIX)/share/icons/hicolor/scalable/apps/monoascii-studio.svg
	rm -f $(PREFIX)/share/icons/hicolor/1024x1024/apps/monoascii-studio.png
	install -m 0644 assets/monoascii-studio.desktop $(PREFIX)/share/applications/monoascii-studio.desktop

uninstall:
	rm -f $(PREFIX)/bin/monoascii
	rm -f $(PREFIX)/share/icons/hicolor/scalable/apps/monoascii-studio.svg
	rm -f $(PREFIX)/share/icons/hicolor/1024x1024/apps/monoascii-studio.png
	rm -f $(PREFIX)/share/applications/monoascii-studio.desktop

clean:
	rm -rf build $(LIB)
