package com.kairo.agent.agent

import org.junit.Assert.assertTrue
import org.junit.Test

class LocalToolCatalogTest {

    @Test
    fun `finds device status and storage for Korean phone info query`() {
        val res = LocalToolCatalog.search("폰 정보 스펙")
        assertTrue("Expected get_device_status in:\n$res", res.contains("get_device_status"))
        assertTrue("Expected get_storage_and_memory in:\n$res", res.contains("get_storage_and_memory"))
    }

    @Test
    fun `finds device status for Korean compound word without space`() {
        val res = LocalToolCatalog.search("폰정보")
        assertTrue("Expected get_device_status in:\n$res", res.contains("get_device_status"))
    }

    @Test
    fun `finds flashlight and alarm for Korean and English queries`() {
        assertTrue(LocalToolCatalog.search("손전등 켜줘").contains("toggle_flashlight"))
        assertTrue(LocalToolCatalog.search("phone status battery").contains("get_device_status"))
        assertTrue(LocalToolCatalog.search("알람 맞추기").contains("set_alarm"))
        assertTrue(LocalToolCatalog.search("날씨").contains("get_weather"))
    }

    @Test
    fun `returns core fallback tools for empty query`() {
        val res = LocalToolCatalog.search("")
        assertTrue(res.contains("get_device_status"))
        assertTrue(res.contains("get_current_time"))
    }

    @Test
    fun `includes root shell only when rootPowerMode is enabled`() {
        val withoutRoot = LocalToolCatalog.search("shell command", rootPowerMode = false)
        val withRoot = LocalToolCatalog.search("shell command", rootPowerMode = true)
        assertTrue(!withoutRoot.contains("run_shell_command"))
        assertTrue(withRoot.contains("run_shell_command"))
    }
}
