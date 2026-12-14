# Збірка прикладу на хості. Той самий код іде в прошивку без змін.
#
#   make            -> ./example
#   make run                  (бере ../data/data_example.bin)
#   make selftest   -> перевірка контрольних сум ініціалізації
#
# Ті самі прапорці, що вимагає лабораторна: без попереджень.

CC      ?= cc
CFLAGS  := -std=c11 -Wall -Wextra -Werror -O2
LDLIBS  := -lm
CORE    := fl_rng.c fl_model.c fl_train.c
SHARD   ?= ../data/data_example.bin

.PHONY: all run selftest clean

all: example

example: example_main.c $(CORE) fl_model.h fl_train.h fl_rng.h
	$(CC) $(CFLAGS) -o $@ example_main.c $(CORE) $(LDLIBS)

run: example
	./example $(SHARD)

selftest: selftest.c $(CORE)
	$(CC) $(CFLAGS) -o selftest_bin selftest.c $(CORE) $(LDLIBS)
	./selftest_bin

clean:
	rm -f example selftest_bin
