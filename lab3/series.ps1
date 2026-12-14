# Run from the repository root, after prepare.py and baselines.py.
param([Parameter(Mandatory=$true)][ValidateSet('K1','K2','K3','K4','K5','K6')][string[]]$Configs,
      [Parameter(Mandatory=$true)][string]$ExpectedSerial,
      [string]$Port='COM5',[switch]$Replay)
$ErrorActionPreference='Stop'
$py='..\.venv\Scripts\python.exe'
$env:LAB_COM=$Port
$env:PYTHONUTF8='1'
$loaded=''
foreach($k in $Configs) {
    $dest=if($Replay){"lab3/results/replay/$k"}else{"lab3/results/$k"}
    if((Test-Path "$dest/F") -or (Test-Path "$dest/L0")) {throw "Existing result $k"}
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    $shard=if($k -in 'K5','K6'){'K4'}else{$k}
    if($loaded -ne $shard){
        $target="lab3/data/$shard/data_0.bin"
        & $py -c "import sys;sys.path.insert(0,'code/host');from fl_model_ref import parse_data_file;from serial.tools.list_ports import comports;from pathlib import Path; x,y=parse_data_file(Path(sys.argv[1]).read_bytes()); assert len(y)==int(sys.argv[2]);assert any(p.device==sys.argv[3] and p.serial_number==sys.argv[4] and p.vid==0x303A and p.pid==0x1001 for p in comports())" $target (@{K1=360;K2=415;K3=152;K4=384}[$shard]) $Port $ExpectedSerial
        if($LASTEXITCODE -ne 0){throw 'Device or data mismatch'}
        & $py -m esptool --chip esp32s3 --port $Port --baud 921600 write-flash 0x210000 $target *> "$dest/write.log"
        if($LASTEXITCODE -ne 0){throw "Flash failed $shard"}
        Start-Sleep -Seconds 4
        $loaded=$shard
    }
    if($Replay){& $py lab3/run.py $k --replay}else{& $py lab3/run.py $k}
    if($LASTEXITCODE -ne 0){throw "Run failed $k"}
}
