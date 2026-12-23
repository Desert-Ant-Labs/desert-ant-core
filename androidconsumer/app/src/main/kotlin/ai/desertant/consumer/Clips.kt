package ai.desertant.consumer

import ai.desertant.clips.Clip
import ai.desertant.clips.Clips
import android.content.Context

suspend fun clips(context: Context, transcript: List<String>): List<Clip> =
    Clips(context).use { it.clips(transcript) }
