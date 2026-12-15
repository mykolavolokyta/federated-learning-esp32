set(core "../../code/device")
idf_component_register(SRCS "main.c" "${core}/fl_rng.c" "${core}/fl_model.c" "${core}/fl_train.c"
    INCLUDE_DIRS "." "${core}"
    PRIV_REQUIRES esp_timer esp_partition esp_driver_usb_serial_jtag mbedtls)
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off -Wall -Wextra -Werror)
