package com.kairo.agent.engine

import com.kairo.agent.data.LocalAccelerator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LiteRtLmModelUtilsTest {

    @Test
    fun supportedModelFileRecognizesLitertlmAndTaskOnly() {
        assertTrue(LiteRtLmModelUtils.isSupportedModelFile("LFM3-VL-2B_a16w8_e9945_npu.litertlm"))
        assertTrue(LiteRtLmModelUtils.isSupportedModelFile("gemma4.LITERTLM"))
        assertTrue(LiteRtLmModelUtils.isSupportedModelFile("model.task"))
        assertFalse(LiteRtLmModelUtils.isSupportedModelFile("model.gguf"))
        assertFalse(LiteRtLmModelUtils.isSupportedModelFile("notes.txt"))
    }

    @Test
    fun formatModelDisplayNameStripsExtensionAndUnderscores() {
        assertEquals(
            "LFM3-VL-2B a16w8 e9945 npu",
            LiteRtLmModelUtils.formatModelDisplayName("/sdcard/Download/LFM3-VL-2B_a16w8_e9945_npu.litertlm")
        )
        assertEquals("Local LiteRT-LM Model", LiteRtLmModelUtils.formatModelDisplayName(""))
    }

    @Test
    fun resolveVisionAcceleratorReturnsNullForTextOnlyModels() {
        assertNull(LiteRtLmModelUtils.resolveVisionAccelerator(false, LocalAccelerator.NPU))
        assertNull(LiteRtLmModelUtils.resolveVisionAccelerator(false, LocalAccelerator.GPU))
        assertNull(LiteRtLmModelUtils.resolveVisionAccelerator(false, LocalAccelerator.CPU))
        assertEquals(
            LocalAccelerator.NPU,
            LiteRtLmModelUtils.resolveVisionAccelerator(true, LocalAccelerator.NPU)
        )
        assertEquals(
            LocalAccelerator.CPU,
            LiteRtLmModelUtils.resolveVisionAccelerator(true, LocalAccelerator.CPU)
        )
    }

    @Test
    fun sanitizeStreamChunkStripsClosedAndUnclosedThinkTagsWhenDisabled() {
        val closed = "<think>internal reasoning</think>\nHello from Exynos 2400 NPU!"
        assertEquals("Hello from Exynos 2400 NPU!", LiteRtLmModelUtils.sanitizeStreamChunk(closed, includeThinking = false))
        assertEquals(closed, LiteRtLmModelUtils.sanitizeStreamChunk(closed, includeThinking = true))

        val partial = "<think>still thinking..."
        assertEquals("", LiteRtLmModelUtils.sanitizeStreamChunk(partial, includeThinking = false))

        val plain = "Direct answer without think tags."
        assertEquals(plain, LiteRtLmModelUtils.sanitizeStreamChunk(plain, includeThinking = false))
    }

    @Test
    fun formatFileSizeFormatsMbAndGbCleanly() {
        assertEquals("0 B", LiteRtLmModelUtils.formatFileSize(0L))
        assertEquals("512 MB", LiteRtLmModelUtils.formatFileSize(512L * 1024L * 1024L))
        assertEquals("1.75 GB", LiteRtLmModelUtils.formatFileSize((1.75 * 1024 * 1024 * 1024).toLong()))
    }
}
