/* TFLM probe for the distilled Nano encoder on a deterministic input window. */
#include <algorithm>
#include <zephyr/kernel.h>
#ifdef CONFIG_CDC_ACM_SERIAL_INITIALIZE_AT_BOOT
#include <zephyr/drivers/uart.h>
#endif
#include <zephyr/sys/printk.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
#ifdef CONFIG_ARCH_POSIX
#include <nsi_main.h>
#endif

#include P13_MODEL_HEADER
#ifdef P13_PCM_PROBE
#include "pcm_probe.h"
#endif

alignas(16) static uint8_t tensor_arena[P13_ARENA_KB * 1024];

static void print_shape(const char *label, const TfLiteTensor *t)
{
	printk("  %s:", label);
	for (int i = 0; i < t->dims->size; i++) {
		printk(" %d", t->dims->data[i]);
	}
	printk(" (%u bytes, type %d)\n", (unsigned)t->bytes, t->type);
}

static int run(void)
{
	const tflite::Model *model = tflite::GetModel(g_model);
	if (model->version() != TFLITE_SCHEMA_VERSION) {
		printk("P13 TFLM FAIL: schema %u != %d\n", (unsigned)model->version(), TFLITE_SCHEMA_VERSION);
		return 1;
	}
	static tflite::MicroMutableOpResolver<8> resolver;
	resolver.AddPad();
	resolver.AddConv2D();
	resolver.AddDepthwiseConv2D();
	resolver.AddAveragePool2D();
	resolver.AddMean();
	resolver.AddReshape();
	resolver.AddQuantize();
	resolver.AddDequantize();

	static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
	if (interpreter.AllocateTensors() != kTfLiteOk) {
		printk("P13 TFLM FAIL: AllocateTensors (arena %d KB too small or op missing)\n", P13_ARENA_KB);
		return 1;
	}
	TfLiteTensor *in = interpreter.input(0);
	const TfLiteTensor *out = interpreter.output(0);
	constexpr int first_frame = 4;
	constexpr int block_frames = P13_BLOCK_FRAMES;
	if (in->type != kTfLiteInt8 || in->bytes != (40 + 4 * (block_frames - 1)) * 128 ||
	    out->type != kTfLiteInt8 || out->bytes != (10 + block_frames - 1) * 128) {
		printk("P13 TFLM FAIL: unexpected encoder tensors\n");
		return 1;
	}

	printk("P13 TFLM model=%s kernels=%s\n", P13_MODEL_NAME,
	       IS_ENABLED(CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS) ? "cmsis-nn" : "reference");
	printk("  model_bytes=%u arena_used=%u arena_reserved=%u\n", g_model_len,
	       (unsigned)interpreter.arena_used_bytes(), (unsigned)sizeof(tensor_arena));
	print_shape("input", in);
	print_shape("output", out);

#ifdef P13_PCM_PROBE
	return run_pcm_probe(interpreter);
#else

#ifdef CONFIG_ARCH_POSIX
	uint32_t invoke_us[1];
#else
	uint32_t invoke_us[5];
#endif
	for (auto &elapsed : invoke_us) {
		for (size_t i = 0; i < in->bytes; ++i) {
			in->data.int8[i] = static_cast<int>(i % 251) - 125;
		}
		uint32_t start = k_cycle_get_32();
		TfLiteStatus status = interpreter.Invoke();
		elapsed = k_cyc_to_us_floor32(k_cycle_get_32() - start);
		if (status != kTfLiteOk) {
			printk("P13 TFLM FAIL: Invoke\n");
			return 1;
		}
	}
#ifndef CONFIG_ARCH_POSIX
	printk("invoke_us:");
	for (auto elapsed : invoke_us) {
		printk(" %u", elapsed);
	}
	printk("\n");
	std::sort(invoke_us, invoke_us + 5);
	printk("median_us=%u max_us=%u\n", invoke_us[2], invoke_us[4]);
#endif
	for (int frame = first_frame; frame < first_frame + block_frames; ++frame) {
		printk("frame%d=", frame);
		for (int i = 0; i < 128; ++i) {
			printk("%02x", (unsigned)(uint8_t)out->data.int8[frame * 128 + i]);
		}
		printk("\n");
	}
	printk("P13 TFLM PASS\n");
	return 0;
#endif
}

int main(void)
{
#ifdef CONFIG_CDC_ACM_SERIAL_INITIALIZE_AT_BOOT
	uint32_t dtr = 0;
	while (!dtr) {
		uart_line_ctrl_get(DEVICE_DT_GET(DT_CHOSEN(zephyr_console)), UART_LINE_CTRL_DTR, &dtr);
		k_msleep(20);
	}
#endif
	int rc = run();
#ifdef CONFIG_ARCH_POSIX
	nsi_exit(rc);
#endif
	return rc;
}
