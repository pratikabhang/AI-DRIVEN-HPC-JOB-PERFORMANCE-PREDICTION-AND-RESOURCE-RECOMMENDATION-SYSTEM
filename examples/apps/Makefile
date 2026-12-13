# Example applications for the "any application" advisor:  make -C examples/apps   (output: build/examples)
OUT ?= ../../build/examples
CC  ?= gcc
CFLAGS ?= -O3 -fopenmp
all: $(OUT)/stencil2d $(OUT)/montecarlo_pi $(OUT)/nbody $(OUT)/fft_bench.py
$(OUT):
	mkdir -p $(OUT)
$(OUT)/%: %.c | $(OUT)
	$(CC) $(CFLAGS) -o $@ $< -lm
$(OUT)/fft_bench.py: fft_bench.py | $(OUT)
	cp $< $@ && chmod +x $@
clean:
	rm -rf $(OUT)
