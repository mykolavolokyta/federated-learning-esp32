/*
 * selftest.c — перевіряє, що наданий код у вас працює так само, як у
 * еталонному розв'язку і на реальній платі.
 *
 *     make selftest
 *
 * Якщо контрольні суми не збігаються — ви щось змінили в fl_rng.c,
 * fl_model.c або у розкладці параметрів.  Далі йти не можна: хост і
 * пристрій будуть мати різні моделі (вимога FL-03).
 */
#include <stdio.h>
#include <string.h>

#include "fl_model.h"
#include "fl_train.h"

static float g_p[FL_MAX_PARAMS], g_g[FL_MAX_PARAMS];

/* CRC-32 (той самий, що zlib.crc32) над упакованими вагами. */
static unsigned crc32(const unsigned char *d, size_t n)
{
    unsigned c = ~0u;
    for (size_t i = 0; i < n; i++) {
        c ^= d[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0xEDB88320u & (unsigned)(-(int)(c & 1u)));
        }
    }
    return ~c;
}

static unsigned weights_crc(const fl_model_t *m)
{
    unsigned char le[FL_MAX_PARAMS * 4];
    for (size_t i = 0; i < m->n_params; i++) {
        unsigned bits;
        memcpy(&bits, &m->p[i], 4);
        le[i * 4 + 0] = (unsigned char)bits;
        le[i * 4 + 1] = (unsigned char)(bits >> 8);
        le[i * 4 + 2] = (unsigned char)(bits >> 16);
        le[i * 4 + 3] = (unsigned char)(bits >> 24);
    }
    return crc32(le, m->n_params * 4);
}

/* Синтетичні дані: клас визначається тим, які входи активні.  Задача
 * проста, бо тест перевіряє код, а не якість моделі. */
#define N_SAMPLES 256
static unsigned char samples[N_SAMPLES][65];
static uint16_t tr[N_SAMPLES], va[N_SAMPLES];

static void get_sample(void *ctx, uint32_t idx, float *x, int *y)
{
    (void)ctx;
    for (int i = 0; i < 64; i++) {
        x[i] = (float)samples[idx][i] * (1.0f / 255.0f);
    }
    *y = samples[idx][64];
}

int main(void)
{
    int fails = 0;
    fl_model_t m;

    /* --- 1. форма і розмір -------------------------------------- */
    if (fl_model_init(&m, 64, 16, 10, g_p, g_g) != 0) {
        puts("FAIL: fl_model_init(64,16,10)");
        return 1;
    }
    printf("params        : %zu (очікувано 1210)\n", m.n_params);
    printf("байтів/напрям : %zu (очікувано 4840)\n", m.n_params * 4);
    if (m.n_params != 1210) {
        puts("FAIL: інша кількість параметрів");
        fails++;
    }

    /* --- 2. детермінована ініціалізація ------------------------- */
    const struct { unsigned seed, crc; } vec[] = {
        {1, 0xf8692cacu},
        {7, 0xc40a1c43u},
    };
    for (unsigned i = 0; i < sizeof vec / sizeof vec[0]; i++) {
        fl_model_init_weights(&m, vec[i].seed);
        const unsigned got = weights_crc(&m);
        printf("init seed=%u    : crc=%08x (очікувано %08x) %s\n",
               vec[i].seed, got, vec[i].crc,
               got == vec[i].crc ? "ok" : "FAIL");
        if (got != vec[i].crc) {
            fails++;
        }
    }

    /* --- 3. форма не ламає межі --------------------------------- */
    if (fl_model_init(&m, 65, 16, 10, g_p, g_g) == 0) {
        puts("FAIL: n_in=65 мав бути відкинутий");
        fails++;
    }
    if (fl_model_init(&m, 64, 0, 10, g_p, g_g) == 0) {
        puts("FAIL: n_hidden=0 мав бути відкинутий");
        fails++;
    }

    /* --- 4. навчання збігається --------------------------------- */
    for (int i = 0; i < N_SAMPLES; i++) {
        const int cls = i % 10;
        memset(samples[i], 0, 65);
        for (int k = 0; k < 6; k++) {
            samples[i][(cls * 6 + k) % 64] = 200;
        }
        samples[i][64] = (unsigned char)cls;
        if (i < N_SAMPLES * 4 / 5) {
            tr[i] = (uint16_t)i;
        } else {
            va[i - N_SAMPLES * 4 / 5] = (uint16_t)i;
        }
    }
    fl_data_t d = {
        .get_sample = get_sample, .ctx = NULL,
        .train_idx = tr, .n_train = N_SAMPLES * 4 / 5,
        .val_idx = va, .n_val = N_SAMPLES / 5,
    };
    fl_model_init(&m, 64, 16, 10, g_p, g_g);
    fl_model_init_weights(&m, 1);

    const fl_result_t first = fl_train(&m, &d, 1, 0.3f, 16, 1u);
    const fl_result_t later = fl_train(&m, &d, 40, 0.3f, 16, 1u);
    const fl_result_t ev = fl_eval(&m, &d, 1);
    printf("навчання      : 1 епоха acc=%.3f -> 41 епоха acc=%.3f, "
           "val acc=%.3f\n", first.acc, later.acc, ev.acc);
    if (!(later.acc > first.acc) || !(later.acc > 0.9f)) {
        puts("FAIL: навчання не сходиться");
        fails++;
    }
    if (!(later.loss == later.loss)) {       /* nan */
        puts("FAIL: втрати nan");
        fails++;
    }

    /* --- 5. валідація не перетинається з тренувальною (FL-04) --- */
    for (uint32_t i = 0; i < d.n_train; i++) {
        for (uint32_t j = 0; j < d.n_val; j++) {
            if (d.train_idx[i] == d.val_idx[j]) {
                puts("FAIL: train і val перетинаються");
                return 1;
            }
        }
    }
    puts("split         : train і val не перетинаються, ok");

    /* --- 6. кліпінг оновлення ----------------------------------- */
    float global[FL_MAX_PARAMS];
    fl_model_init_weights(&m, 1);
    memcpy(global, m.p, m.n_params * sizeof(float));
    fl_train(&m, &d, 5, 0.3f, 16, 1u);
    const float before = fl_model_delta_norm(&m, global);
    const float scale = fl_clip_update(&m, global, before / 2.0f);
    const float after = fl_model_delta_norm(&m, global);
    printf("кліпінг       : %.4f -> %.4f (коеф %.4f) %s\n", before, after,
           scale, (after < before * 0.51f) ? "ok" : "FAIL");
    if (!(after < before * 0.51f)) {
        fails++;
    }

    printf("\n%s\n", fails ? "ЄСТЬ ПОМИЛКИ" : "усі перевірки пройдено");
    return fails ? 1 : 0;
}
