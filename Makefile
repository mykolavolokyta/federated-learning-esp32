PORT ?= COM5
PY ?= python
IMAGE := lr1-idf:5.5.2
RUN = docker run --rm -v "$(CURDIR):/work" -w /work $(IMAGE)
.PHONY: image build flash monitor test
image:
	docker build -t $(IMAGE) docker
build:
	$(RUN) idf.py -C firmware -DIDF_TARGET=esp32s3 build
flash:
	$(PY) -m esptool --chip esp32s3 --port $(PORT) -b 921600 write-flash 0 firmware/build/bootloader/bootloader.bin 0x8000 firmware/build/partition_table/partition-table.bin 0x10000 firmware/build/fl_node.bin 0x210000 code/data/data_0.bin
monitor:
	$(PY) -m serial.tools.miniterm $(PORT) 115200 --eol LF --echo
test:
	$(RUN) make -C code/device selftest run
	$(PY) code/host/fl_model_ref.py
