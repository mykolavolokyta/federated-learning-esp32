#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/usb_serial_jtag.h"
#include "esp_chip_info.h"
#include "esp_system.h"
#include "esp_mac.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_rom_crc.h"
#include "mbedtls/base64.h"
#include "fl_train.h"
#include "fl_rng.h"

#define BYTES (1210 * 4)
#define MAX_SAMPLES 512
static float weights[FL_MAX_PARAMS], grads[FL_MAX_PARAMS], global[FL_MAX_PARAMS];
static fl_model_t model;
static fl_data_t data;
static uint8_t samples[MAX_SAMPLES][65];
static uint16_t order[MAX_SAMPLES];
static unsigned fits, uploads, downloads;
static char line[1100];
static uint8_t encoded[6457];

static long long ms(void) { return esp_timer_get_time()/1000; }
static unsigned crc(const void *p, size_t n) { return esp_rom_crc32_le(0,p,n); }

static void reply(const char *fmt, ...)
{
    char out[1152];
    va_list args;
    va_start(args,fmt);
    int n=vsnprintf(out,sizeof(out)-2,fmt,args);
    va_end(args);
    if(n<0 || n>(int)sizeof(out)-3) return;
    out[n++]='\r';
    out[n++]='\n';
    usb_serial_jtag_write_bytes(out,n,pdMS_TO_TICKS(500));
}

static int read_line(TickType_t timeout)
{
    size_t n=0;
    for(;;){
        char c;
        if(usb_serial_jtag_read_bytes(&c,1,timeout)!=1) return -1;
        if(c=='\r') continue;
        if(c=='\n') break;
        if(n<sizeof(line)-1) line[n++]=c;
        else n=sizeof(line);
    }
    if(n>=sizeof(line)) return -1;
    line[n]=0;
    return (int)n;
}

static void sample(void *ctx, uint32_t i, float *x, int *y)
{
    (void)ctx;
    for(int j=0;j<64;j++) x[j]=samples[i][j]*(1.0f/255.0f);
    *y=samples[i][64];
}

static void split(uint32_t count)
{
    for(uint32_t i=0;i<count;i++) order[i]=i;
    uint32_t seed=fl_rng_seed(12345);
    fl_rng_shuffle_u16(order,count,&seed);
    uint32_t train=count-count/5;
    data=(fl_data_t){.get_sample=sample,.n_train=train,.n_val=count/5,
                     .train_idx=order,.val_idx=order+train};
}

static bool load_data(void)
{
    const esp_partition_t *p=esp_partition_find_first(ESP_PARTITION_TYPE_DATA,0x40,"samples");
    uint32_t h[5];
    if(!p || esp_partition_read(p,0,h,sizeof(h)) || h[0]!=0x53444c46 ||
       h[1]!=0x00400001 || (h[2]&65535)!=10 || h[3]<5 || h[3]>MAX_SAMPLES) return false;
    const size_t bytes=h[3]*sizeof(samples[0]);
    if(sizeof(h)+bytes>p->size || esp_partition_read(p,sizeof(h),samples,bytes) ||
       crc(samples,bytes)!=h[4]) return false;
    for(uint32_t i=0;i<h[3];i++) if(samples[i][64]>=10) return false;
    split(h[3]);
    return true;
}

static void receive(unsigned expected)
{
    reply("READY");
    for(int off=0;off<6456;off+=1024){
        int n=read_line(pdMS_TO_TICKS(2000));
        if(n!=(off==6144?312:1024)){ reply("ERR length"); return; }
        memcpy(encoded+off,line,n);
    }
    size_t count;
    if(mbedtls_base64_decode((uint8_t*)grads,BYTES,&count,encoded,6456) ||
       count!=BYTES || crc(grads,BYTES)!=expected){ reply("ERR crc"); return; }
    for(int i=0;i<1210;i++) if(!isfinite(grads[i])){ reply("ERR weights"); return; }
    memcpy(weights,grads,BYTES);
    memcpy(global,weights,BYTES);
    split(data.n_train+data.n_val);
    uploads++;
    reply("EV t=%lld op=setw bytes=%d crc=%08x",ms(),BYTES,expected);
    reply("OK crc=%08x",expected);
}

static void dispatch(void)
{
    unsigned expected;
    int epochs;
    float lr;
    char extra;
    if(!line[0]) reply("ERR empty");
    else if(!strcasecmp(line,"help")) reply("OK info heap restart CRC SETW <crc> GETW FIT <epochs> <lr> EVAL");
    else if(!strcasecmp(line,"info")){
        uint8_t mac[6];
        esp_efuse_mac_get_default(mac);
        esp_chip_info_t chip;
        esp_chip_info(&chip);
        reply("OK chip=ESP32-S3 rev=%u idf=%s id=%02x%02x%02x fw=0.5 free=%u shape=64-16-10 params=1210 n=%u train=%u val=%u fits=%u setw=%u getw=%u rx_weights=%u tx_weights=%u",
              (unsigned)chip.revision,esp_get_idf_version(),mac[3],mac[4],mac[5],
              (unsigned)esp_get_free_heap_size(),(unsigned)(data.n_train+data.n_val),
              (unsigned)data.n_train,(unsigned)data.n_val,fits,uploads,downloads,uploads*BYTES,downloads*BYTES);
    } else if(!strcasecmp(line,"heap")){
        reply("OK free=%u min=%u stack=%u stack_size=%u",(unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
              (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
              (unsigned)uxTaskGetStackHighWaterMark(NULL),(unsigned)CONFIG_ESP_MAIN_TASK_STACK_SIZE);
    } else if(!strcasecmp(line,"restart")){
        reply("OK restart");
        vTaskDelay(pdMS_TO_TICKS(150));
        esp_restart();
    } else if(!data.n_train) reply("ERR data");
    else if(!strcmp(line,"CRC")) reply("OK crc=%08x",crc(weights,BYTES));
    else if(sscanf(line,"SETW %8x %c",&expected,&extra)==1) receive(expected);
    else if(!strcmp(line,"GETW")){
        size_t len;
        if(mbedtls_base64_encode(encoded,sizeof(encoded),&len,(uint8_t*)weights,BYTES)){
            reply("ERR encoding"); return;
        }
        for(size_t off=0;off<len;off+=1024) reply("W %.1024s",(char*)encoded+off);
        downloads++;
        reply("EV t=%lld op=getw bytes=%d crc=%08x",ms(),BYTES,crc(weights,BYTES));
        reply("OK crc=%08x",crc(weights,BYTES));
    } else if(!strcmp(line,"EVAL")){
        long long start=esp_timer_get_time();
        fl_result_t ev=fl_eval(&model,&data,1);
        long long elapsed=esp_timer_get_time()-start;
        reply("EV t=%lld op=eval n=%u eval_us=%lld acc=%.6f",ms(),(unsigned)data.n_val,elapsed,ev.acc);
        reply("OK loss=%.6f acc=%.6f eval_us=%lld",ev.loss,ev.acc,elapsed);
    } else if(sscanf(line,"FIT %4d %f %c",&epochs,&lr,&extra)==2){
        if(epochs<1 || epochs>20 || !(lr>0 && lr<=1)){ reply("ERR arguments"); return; }
        reply("EV t=%lld op=fit_begin epochs=%d lr=%.5f",ms(),epochs,lr);
        long long start=ms();
        fl_result_t tr=fl_train(&model,&data,epochs,lr,16,1);
        long long elapsed=ms()-start;
        fits++;
        reply("EV t=%lld op=fit_end ms=%lld fits=%u",ms(),elapsed,fits);
        reply("OK loss=%.6f acc=%.6f ms=%lld delta=%.6f",tr.loss,tr.acc,elapsed,fl_model_delta_norm(&model,global));
    } else reply("ERR unknown");
}

// ESP-IDF calls app_main in its own FreeRTOS task. Only this task owns USB.
void app_main(void)
{
    usb_serial_jtag_driver_config_t cfg={.rx_buffer_size=8192,.tx_buffer_size=8192};
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    if(fl_model_init(&model,64,16,10,weights,grads)!=0) abort();
    fl_model_init_weights(&model,1);
    memcpy(global,weights,BYTES);
    load_data();
    strcpy(line,"INFO");
    dispatch();
    for(;;){
        if(read_line(portMAX_DELAY)<0) reply("ERR length");
        else dispatch();
    }
}
