/*
 * example_main.c — приклад підключення наданого коду + самоперевірка.
 *
 * Збирається і запускається на лептопі:
 *
 *     make
 *     ./example ../data/data_example.bin
 *
 * Те, що тут зроблено «на хості», на платі робиться так само — міняється
 * лише реалізація get_sample(): замість масиву в пам'яті вона читає
 * розділ флеш-пам'яті.  Решта (fl_train, fl_eval, буфери) ідентична.
 *
 * Запустіть це ПЕРШИМ, до того як щось писати для плати: ви побачите
 * очікувані числа й матимете з чим порівнювати.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fl_model.h"
#include "fl_rng.h"
#include "fl_train.h"

/* ---------- буфери: статичні, не на стеку (3 x 4840 B = 14.5 КБ) ---- */

static float g_params[FL_MAX_PARAMS];
static float g_grads[FL_MAX_PARAMS];
static float g_global[FL_MAX_PARAMS];   /* копія вагів від сервера */
static fl_model_t g_model;

/* ---------- ВАША ЧАСТИНА: доступ до локальних даних ---------------- */
/*
 * Тут дані просто лежать у пам'яті.  На платі замініть тіло
 * get_sample() на читання свого сховища — решта коду не зміниться.
 */
typedef struct {
    const unsigned char *payload;   /* n_samples x (n_feat + 1) */
    unsigned n_feat;
} store_t;

static void get_sample(void *ctx, uint32_t idx, float *x, int *y)
{
    const store_t *st = ctx;
    const unsigned char *s = st->payload + (size_t)idx * (st->n_feat + 1);
    for (unsigned i = 0; i < st->n_feat; i++) {
        x[i] = (float)s[i] * (1.0f / 255.0f);   /* контракт даних */
    }
    *y = s[st->n_feat];
}

/* ---------- читання файлу даних (формат з п. 5.1) ------------------ */

static unsigned char blob[256 * 1024];
static uint16_t train_idx[2048], val_idx[2048];

static unsigned rd16(const unsigned char *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}

static unsigned rd32(const unsigned char *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8) |
           ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <data_N.bin>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    const size_t len = fread(blob, 1, sizeof blob, f);
    fclose(f);
    if (len < 20 || rd32(blob) != 0x53444C46u) {   /* "FLDS" */
        fprintf(stderr, "не той формат файлу даних\n");
        return 1;
    }
    const unsigned n_feat = rd16(blob + 6);
    const unsigned n_cls = rd16(blob + 8);
    const unsigned n = rd32(blob + 12);
    store_t store = {blob + 20, n_feat};
    printf("дані    : n=%u ознак=%u класів=%u\n", n, n_feat, n_cls);

    /* Поділ 80/20.  У справжній роботі індекси треба перемішати перед
     * поділом, інакше валідація буде зміщеною за класами. */
    static uint16_t all[2048];
    for (unsigned i = 0; i < n && i < 2048; i++) {
        all[i] = (uint16_t)i;
    }
    uint32_t s = fl_rng_seed(12345u);
    fl_rng_shuffle_u16(all, n, &s);

    const uint32_t n_val = n / 5;
    const uint32_t n_train = n - n_val;
    memcpy(train_idx, all, n_train * sizeof(uint16_t));
    memcpy(val_idx, all + n_train, n_val * sizeof(uint16_t));

    fl_data_t data = {
        .get_sample = get_sample,
        .ctx = &store,
        .train_idx = train_idx,
        .n_train = n_train,
        .val_idx = val_idx,
        .n_val = n_val,
    };

    if (fl_model_init(&g_model, (int)n_feat, 16, (int)n_cls,
                      g_params, g_grads) != 0) {
        fprintf(stderr, "fl_model_init: bad shape\n");
        return 1;
    }
    printf("model   : %d->%d->%d, %zu params, %zu B per direction\n",
           g_model.n_in, g_model.n_hidden, g_model.n_out,
           g_model.n_params, g_model.n_params * 4);
    printf("split   : train=%u val=%u\n", n_train, n_val);

    /* --- так виглядає один раунд федерації на стороні клієнта --- */

    fl_model_init_weights(&g_model, 1);                /* ваги раунду 0 */
    memcpy(g_global, g_params, g_model.n_params * sizeof(float));

    printf("\n%-8s %10s %9s %9s\n", "епохи", "train loss", "train acc",
           "val acc");
    int total = 0;
    const int plan[] = {1, 2, 4, 8, 15};
    for (unsigned i = 0; i < sizeof plan / sizeof plan[0]; i++) {
        const fl_result_t tr = fl_train(&g_model, &data, plan[i], 0.3f,
                                        16, 1u);
        const fl_result_t ev = fl_eval(&g_model, &data, 1);
        total += plan[i];
        printf("%-8d %10.4f %9.3f %9.3f\n", total, tr.loss, tr.acc,
               ev.acc);
    }

    const float dn = fl_model_delta_norm(&g_model, g_global);
    printf("\nнорма оновлення раунду ||p - global||_2 = %.4f\n", dn);

    const float scale = fl_clip_update(&g_model, g_global, 5.0f);
    printf("після кліпінгу на 5.0: коефіцієнт %.4f, норма %.4f\n", scale,
           fl_model_delta_norm(&g_model, g_global));

    puts("\nOK");
    return 0;
}
