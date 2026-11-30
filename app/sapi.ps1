$ErrorActionPreference = "Stop"
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$wav = New-Object System.IO.MemoryStream
try {
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'es' } | Select-Object -First 1
    if (-not $voice) { throw "Falta una voz de escritorio en espanol." }
    $synth.SelectVoice($voice.VoiceInfo.Name)
    $synth.SetOutputToWaveStream($wav)
    $synth.Speak([Console]::In.ReadToEnd())
    $synth.SetOutputToNull()
    $wav.Position = 0
    $wav.CopyTo([Console]::OpenStandardOutput())
} finally {
    $synth.Dispose()
    $wav.Dispose()
}

