param([switch]$StartBoth)
# Squares Offline Solver Desktop App v23.2 (Native Windows WPF, 100% Offline)
# Requires Windows PowerShell 5.1+ (.NET Framework WPF, built into Windows)

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.Drawing

# Single-instance guard
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\SquaresOfflineSolverApp_v4', [ref]$createdNew)
if (-not $createdNew) {
    [System.Windows.MessageBox]::Show(
        "Squares 离线求解器已经在运行中，请查看任务栏窗口。",
        "Squares 离线求解器 v23.2",
        [System.Windows.MessageBoxButton]::OK,
        [System.Windows.MessageBoxImage]::Information
    ) | Out-Null
    exit 0
}

$RootDir     = Split-Path -Parent $PSScriptRoot
$AppDir      = Join-Path $RootDir 'app'
$ResultsDir  = Join-Path $RootDir 'results'
$PythonW     = Join-Path $RootDir 'runtime\pythonw.exe'
$PythonExe   = Join-Path $RootDir 'runtime\python.exe'
$WorkerPy    = Join-Path $AppDir 'worker_runner.py'
$SyncPy      = Join-Path $AppDir 'sync_from_research.py'
$PidFile     = Join-Path $AppDir 'solver.pid'
$LogFile     = Join-Path $AppDir 'solver_live.log'
$SettingsFile= Join-Path $AppDir 'settings.json'
$StopFile    = Join-Path $RootDir 'STOP.txt'
$StateFile   = Join-Path $RootDir '.learner_state.json'
$IconFile    = Join-Path $AppDir 'squares_app.ico'
$BaselineVal = [decimal]'22.05866761924274449502929513'
$OvernightFile = Join-Path $AppDir 'v23_overnight.json'
$AltStopFile = Join-Path $RootDir 'STOP_CODEX.txt'
$RouteNames = [ordered]@{ periodic = '周期拼接'; seam = '接缝'; forge = 'FF'; cut = '加权切分'; replay = '再搜索' }

# Load persisted settings
$savedMode   = 'both'
$savedTarget = '22.00'
if (Test-Path $SettingsFile) {
    try {
        $cfg = Get-Content $SettingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($cfg.mode)   { $savedMode = [string]$cfg.mode }
        if ($cfg.target) { $savedTarget = [string]$cfg.target }
    } catch {}
}

function Save-AppSettings([string]$mode, [string]$target) {
    try {
        @{ mode = $mode; target = $target } | ConvertTo-Json | Set-Content -Path $SettingsFile -Encoding UTF8
    } catch {}
}

[xml]$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Squares 离线求解器 v23.2"
        Width="960" Height="700" MinWidth="860" MinHeight="600"
        WindowStartupLocation="CenterScreen"
        Background="#0D1117" Foreground="#E6EDF3"
        FontFamily="Microsoft YaHei UI, Segoe UI">
    <Window.Resources>
        <Style x:Key="CardBorder" TargetType="Border">
            <Setter Property="Background" Value="#161B22"/>
            <Setter Property="BorderBrush" Value="#30363D"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="CornerRadius" Value="10"/>
            <Setter Property="Padding" Value="14,12"/>
        </Style>
        <Style x:Key="PrimaryBtn" TargetType="Button">
            <Setter Property="Background" Value="#238636"/>
            <Setter Property="Foreground" Value="#FFFFFF"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="FontSize" Value="14"/>
            <Setter Property="Padding" Value="18,9"/>
            <Setter Property="BorderThickness" Value="0"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="bd" Background="{TemplateBinding Background}" CornerRadius="8" Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="bd" Property="Background" Value="#2EA043"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="bd" Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>
        <Style x:Key="DangerBtn" TargetType="Button">
            <Setter Property="Background" Value="#B91C1C"/>
            <Setter Property="Foreground" Value="#FFFFFF"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="FontSize" Value="14"/>
            <Setter Property="Padding" Value="18,9"/>
            <Setter Property="BorderThickness" Value="0"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="bd" Background="{TemplateBinding Background}" CornerRadius="8" Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="bd" Property="Background" Value="#DC2626"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="bd" Property="Opacity" Value="0.40"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>
        <Style x:Key="GhostBtn" TargetType="Button">
            <Setter Property="Background" Value="#21262D"/>
            <Setter Property="Foreground" Value="#E6EDF3"/>
            <Setter Property="FontSize" Value="12.5"/>
            <Setter Property="Padding" Value="11,7"/>
            <Setter Property="BorderBrush" Value="#30363D"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="1" CornerRadius="7" Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="bd" Property="Background" Value="#30363D"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>
        <Style x:Key="ModeRadio" TargetType="RadioButton">
            <Setter Property="Foreground" Value="#C9D1D9"/>
            <Setter Property="FontSize" Value="13"/>
            <Setter Property="Margin" Value="0,0,14,0"/>
            <Setter Property="VerticalContentAlignment" Value="Center"/>
            <Setter Property="Cursor" Value="Hand"/>
        </Style>
    </Window.Resources>

    <Grid Margin="18,16,18,16">
        <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
        </Grid.RowDefinitions>

        <!-- Row 0: Header -->
        <Grid Grid.Row="0" Margin="0,0,0,14">
            <Grid.ColumnDefinitions>
                <ColumnDefinition Width="*"/>
                <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>
            <StackPanel Orientation="Vertical">
                <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                    <TextBlock Text="Squares 离线求解器" FontSize="22" FontWeight="Bold" Foreground="#F0F6FC"/>
                    <Border Background="#1F6FEB" CornerRadius="5" Padding="7,2" Margin="10,4,0,2" VerticalAlignment="Center">
                        <TextBlock Text="v23.2" FontSize="11" FontWeight="SemiBold" Foreground="#FFFFFF"/>
                    </Border>
                </StackPanel>
                <TextBlock Text="周期拼接、加权切分与接缝搜索 · GPU 筛选 · CPU 精修 · 双认证"
                           FontSize="12" Foreground="#8B949E" Margin="0,3,0,0"/>
            </StackPanel>
            <Border x:Name="StatusBadge" Grid.Column="1" Background="#162A22" BorderBrush="#238636" BorderThickness="1"
                    CornerRadius="16" Padding="14,6" VerticalAlignment="Center">
                <TextBlock x:Name="StatusText" Text="● 已停止 · 显卡空闲" FontSize="13" FontWeight="SemiBold" Foreground="#3FB950"/>
            </Border>
        </Grid>

        <!-- Row 1: 4 Metric Cards -->
        <UniformGrid Grid.Row="1" Columns="4" Margin="0,0,0,12">
            <!-- Card 1: Certified Best Score -->
            <Border Style="{StaticResource CardBorder}" Margin="0,0,8,0">
                <StackPanel>
                    <TextBlock Text="当前双认证最优分" FontSize="12" Foreground="#8B949E"/>
                    <TextBlock x:Name="ScoreText" Text="--" FontSize="17.5" FontWeight="Bold"
                               FontFamily="Consolas" Foreground="#58A6FF" Margin="0,5,0,3"/>
                    <TextBlock x:Name="ScoreSubText" Text="加载中..." FontSize="11.5" Foreground="#3FB950"/>
                </StackPanel>
            </Border>

            <!-- Card 2: Target Progress -->
            <Border Style="{StaticResource CardBorder}" Margin="4,0,4,0">
                <StackPanel>
                    <Grid>
                        <TextBlock Text="距离目标分数" FontSize="12" Foreground="#8B949E" VerticalAlignment="Center"/>
                        <StackPanel Orientation="Horizontal" HorizontalAlignment="Right">
                            <TextBlock Text="目标:" FontSize="11.5" Foreground="#8B949E" VerticalAlignment="Center" Margin="0,0,4,0"/>
                            <TextBox x:Name="TargetInput" Text="22.00" Width="56" FontSize="12" FontFamily="Consolas"
                                     Background="#0D1117" Foreground="#F0F6FC" BorderBrush="#30363D" Padding="4,1"
                                     HorizontalContentAlignment="Center"/>
                        </StackPanel>
                    </Grid>
                    <TextBlock x:Name="GapText" Text="--" FontSize="20" FontWeight="Bold"
                               FontFamily="Consolas" Foreground="#F0F6FC" Margin="0,4,0,5"/>
                    <ProgressBar x:Name="GoalProgress" Height="7" Minimum="0" Maximum="100" Value="1"
                                 Background="#21262D" Foreground="#38BDF8" BorderThickness="0"/>
                </StackPanel>
            </Border>

            <!-- Card 3: GPU Monitor -->
            <Border Style="{StaticResource CardBorder}" Margin="4,0,4,0">
                <StackPanel>
                    <TextBlock Text="显卡实时状态 (72°C 温控)" FontSize="12" Foreground="#8B949E"/>
                    <TextBlock x:Name="GpuTempText" Text="-- °C  |  --%" FontSize="20" FontWeight="Bold"
                               FontFamily="Consolas" Foreground="#3FB950" Margin="0,5,0,3"/>
                    <TextBlock x:Name="GpuVramText" Text="显存: -- MiB" FontSize="11.5" Foreground="#8B949E"/>
                </StackPanel>
            </Border>

            <!-- Card 4: Learning & Milestones -->
            <Border Style="{StaticResource CardBorder}" Margin="8,0,0,0">
                <StackPanel>
                    <TextBlock Text="累计搜索与存档" FontSize="12" Foreground="#8B949E"/>
                    <TextBlock x:Name="EpText" Text="0 轮" FontSize="20" FontWeight="Bold"
                               FontFamily="Consolas" Foreground="#D2A8FF" Margin="0,5,0,3"/>
                    <TextBlock x:Name="ArchiveText" Text="精英库: --  |  里程碑: --" FontSize="11.5" Foreground="#8B949E"/>
                </StackPanel>
            </Border>
        </UniformGrid>

        <!-- Row 2: Control Bar -->
        <Border Grid.Row="2" Style="{StaticResource CardBorder}" Margin="0,0,0,12">
            <Grid>
                <Grid.RowDefinitions>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="Auto"/>
                </Grid.RowDefinitions>

                <StackPanel Grid.Row="0" Orientation="Horizontal" Margin="0,0,0,10" VerticalAlignment="Center">
                    <TextBlock Text="运行模式：" FontSize="13" FontWeight="SemiBold" Foreground="#E6EDF3" VerticalAlignment="Center" Margin="0,0,10,0"/>
                    <RadioButton x:Name="ModeBoth" GroupName="RunMode" Content="混合模式 (RTX 5090 + CPU)" Style="{StaticResource ModeRadio}" IsChecked="True"/>
                    <RadioButton x:Name="ModeGpu"  GroupName="RunMode" Content="GPU 模式 (少量 CPU)" Style="{StaticResource ModeRadio}"/>
                    <RadioButton x:Name="ModeCpu"  GroupName="RunMode" Content="仅 CPU 模式 (不占显卡)" Style="{StaticResource ModeRadio}"/>
                </StackPanel>

                <Grid Grid.Row="1">
                    <Grid.ColumnDefinitions>
                        <ColumnDefinition Width="Auto"/>
                        <ColumnDefinition Width="*"/>
                    </Grid.ColumnDefinitions>
                    <StackPanel Grid.Column="0" Orientation="Horizontal">
                        <Button x:Name="BtnStart" Content="▶  开始离线计算" Style="{StaticResource PrimaryBtn}" Margin="0,0,10,0"/>
                        <Button x:Name="BtnStop"  Content="⏹  安全停止" Style="{StaticResource DangerBtn}" IsEnabled="False"/>
                    </StackPanel>
                    <StackPanel Grid.Column="1" Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
                        <Button x:Name="BtnSyncResearch" Content="🔄 同步研究板" Style="{StaticResource GhostBtn}" Margin="0,0,7,0"/>
                        <Button x:Name="BtnOpenResults"  Content="📂 结果目录" Style="{StaticResource GhostBtn}" Margin="0,0,7,0"/>
                        <Button x:Name="BtnOpenBest"     Content="📄 最优 CSV" Style="{StaticResource GhostBtn}" Margin="0,0,7,0"/>
                        <Button x:Name="BtnClearLog"     Content="🧹 清屏" Style="{StaticResource GhostBtn}"/>
                    </StackPanel>
                </Grid>
                <Grid Grid.Row="2" Margin="0,10,0,0">
                    <Grid.ColumnDefinitions>
                        <ColumnDefinition Width="*"/>
                        <ColumnDefinition Width="Auto"/>
                    </Grid.ColumnDefinitions>
                    <TextBlock x:Name="SessionText" Foreground="#79C0FF" FontSize="12" TextTrimming="CharacterEllipsis"/>
                    <TextBlock x:Name="QueueText" Grid.Column="1" Foreground="#C9D1D9" FontSize="12" Margin="12,0,0,0"/>
                </Grid>
            </Grid>
        </Border>

        <!-- Row 3: Live Terminal Log -->
        <Border Grid.Row="3" Background="#090D12" BorderBrush="#30363D" BorderThickness="1" CornerRadius="10" Padding="10">
            <Grid>
                <Grid.RowDefinitions>
                    <RowDefinition Height="Auto"/>
                    <RowDefinition Height="*"/>
                </Grid.RowDefinitions>
                <Grid Grid.Row="0" Margin="2,0,2,6">
                    <TextBlock x:Name="RoutesText" Text="实时求解日志" ToolTip="日志文件 app\solver_live.log" FontSize="12" Foreground="#8B949E" Margin="0,0,130,0" TextTrimming="CharacterEllipsis"/>
                    <CheckBox x:Name="ChkAutoScroll" Content="自动滚动到底部" IsChecked="True" HorizontalAlignment="Right"
                              Foreground="#8B949E" FontSize="11.5"/>
                </Grid>
                <TextBox x:Name="LogBox" Grid.Row="1"
                         Background="#090D12" Foreground="#C9D1D9"
                         FontFamily="Consolas" FontSize="12"
                         IsReadOnly="True" BorderThickness="0"
                         VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Auto"
                         TextWrapping="NoWrap" AcceptsReturn="True"/>
            </Grid>
        </Border>

        <!-- Row 4: Footer -->
        <Grid Grid.Row="4" Margin="2,8,2,0">
            <TextBlock x:Name="FooterText" Text="就绪 · 每降低 0.001 自动双认证备份到 results\"
                       FontSize="11.5" Foreground="#6E7681"/>
            <TextBlock x:Name="WorkDirText" Text="工作目录: ." FontSize="11.5" Foreground="#6E7681" HorizontalAlignment="Right"/>
        </Grid>
    </Grid>
</Window>
"@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

if (Test-Path $IconFile) {
    try {
        $uri = New-Object System.Uri($IconFile, [System.UriKind]::Absolute)
        $window.Icon = [System.Windows.Media.Imaging.BitmapFrame]::Create($uri)
    } catch {}
}

# Bind controls
$SessionText     = $window.FindName('SessionText')
$QueueText       = $window.FindName('QueueText')
$RoutesText      = $window.FindName('RoutesText')
$StatusBadge     = $window.FindName('StatusBadge')
$StatusText      = $window.FindName('StatusText')
$ScoreText       = $window.FindName('ScoreText')
$ScoreSubText    = $window.FindName('ScoreSubText')
$TargetInput     = $window.FindName('TargetInput')
$GapText         = $window.FindName('GapText')
$GoalProgress    = $window.FindName('GoalProgress')
$GpuTempText     = $window.FindName('GpuTempText')
$GpuVramText     = $window.FindName('GpuVramText')
$EpText          = $window.FindName('EpText')
$ArchiveText     = $window.FindName('ArchiveText')
$ModeBoth        = $window.FindName('ModeBoth')
$ModeGpu         = $window.FindName('ModeGpu')
$ModeCpu         = $window.FindName('ModeCpu')
$BtnStart        = $window.FindName('BtnStart')
$BtnStop         = $window.FindName('BtnStop')
$BtnSyncResearch = $window.FindName('BtnSyncResearch')
$BtnOpenResults  = $window.FindName('BtnOpenResults')
$BtnOpenBest     = $window.FindName('BtnOpenBest')
$BtnClearLog     = $window.FindName('BtnClearLog')
$ChkAutoScroll   = $window.FindName('ChkAutoScroll')
$LogBox          = $window.FindName('LogBox')
$FooterText      = $window.FindName('FooterText')
$WorkDirText     = $window.FindName('WorkDirText')
if ($WorkDirText) { $WorkDirText.Text = "工作目录: $RootDir" }
if ($FooterText)  { $FooterText.Text  = "v23.2 就绪 · 每降低 0.001 自动双认证备份到 $ResultsDir" }

# Restore mode/target
$TargetInput.Text = $savedTarget
if ($savedMode -eq 'gpu') { $ModeGpu.IsChecked = $true }
elseif ($savedMode -eq 'cpu') { $ModeCpu.IsChecked = $true }
else { $ModeBoth.IsChecked = $true }

$script:StoppingRequested = $false
$script:LastLogPos        = 0L
$script:CurrentBestCsv    = $null
$script:TickCount         = 0
$script:LastRoute         = ''
$script:LastQueue         = ''
$script:LastStats         = ''
$script:LogRemainder      = ''
$script:SmiProc           = $null
$script:ExternalGpuPid    = $null
$script:LastExtCheck      = [DateTime]::MinValue

function Get-SelectedMode {
    if ($ModeGpu.IsChecked) { return 'gpu' }
    if ($ModeCpu.IsChecked) { return 'cpu' }
    return 'both'
}

function Get-SolverProcessInfo {
    if (-not (Test-Path $PidFile)) { return $null }
    try {
        $lines = @(Get-Content $PidFile -Encoding UTF8 -ErrorAction SilentlyContinue)
        if (-not $lines -or $lines.Count -lt 1) { return $null }
        $supPid = [int]$lines[0]
        $runPid = if ($lines.Count -ge 2) { [int]$lines[1] } else { 0 }
        $mode   = if ($lines.Count -ge 3) { $lines[2] } else { 'both' }
        $aliveSup = Get-Process -Id $supPid -ErrorAction SilentlyContinue
        $aliveRun = if ($runPid -gt 0) { Get-Process -Id $runPid -ErrorAction SilentlyContinue } else { $null }
        if ($aliveSup.Path -in @($PythonExe,$PythonW) -or $aliveRun.Path -in @($PythonExe,$PythonW)) {
            $target = if ($lines.Count -ge 4) { $lines[3] } else { $null }
            return @{ SupPid = $supPid; RunPid = $runPid; Mode = $mode; Target = $target }
        }
        # The supervisor owns this file. Never remove it while it may be rewritten.
    } catch {}
    return $null
}

function Get-OvernightStatus {
    if (-not (Test-Path -LiteralPath $OvernightFile)) { return $null }
    try {
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $fs = [System.IO.File]::Open($OvernightFile, 'Open', 'Read', $share)
        try {
            $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8)
            return ($sr.ReadToEnd() | ConvertFrom-Json -ErrorAction Stop)
        } finally { $fs.Dispose() }
    } catch { return $null }
}

function Test-BlockShortcutStart {
    if ((Test-Path -LiteralPath $PidFile) -or (Test-Path -LiteralPath $StopFile) -or (Test-Path -LiteralPath $AltStopFile)) { return $true }
    if (-not (Test-Path -LiteralPath $OvernightFile)) { return $false }
    # Let an explicit desktop launch start a fresh run only after a normal exit.
    $night = Get-OvernightStatus
    return ($night.status -ne 'completed')
}

function Update-RouteSummary([string]$chunk) {
    $lines = ($script:LogRemainder + $chunk) -split '\r?\n'
    $script:LogRemainder = $lines[-1]
    for ($i = 0; $i -lt $lines.Count - 1; $i++) {
        $line = $lines[$i]
        if ($line -match '^========== \[.*启动') {
            $script:LastStats = $script:LastQueue = $script:LastRoute = ''
            $RoutesText.ToolTip = '日志文件 app\solver_live.log'
        } elseif ($line -match '^ep=(\d+).*\bq=(\d+)\+(\d+)') {
            $script:LastQueue = '第 {0} 轮 · 已提交 {1} · 等待 {2}' -f $Matches[1], $Matches[2], $Matches[3]
        } elseif ($line -match '^\s*\[V23-(periodic|cut|replay|seam|forge)\].*?\bn=\s*(\d+)') {
            $script:LastRoute = '{0} n={1}' -f $RouteNames[$Matches[1]], $Matches[2]
        } elseif ($line -match '^\s*\[FF-YIELD\]\s+(\{.*\})$') {
            try {
                $summary = $Matches[1] | ConvertFrom-Json -ErrorAction Stop
                $tips = foreach ($key in $RouteNames.Keys) {
                    $row = $summary.$key
                    if ($row -and $row[0] -gt 0) {
                        '{0}    {1} 批    {2:N2} 秒    降分 {3:N5} × 10⁻⁶' -f $RouteNames[$key], $row[0], $row[1], $row[2]
                    }
                }
                if ($tips) {
                    $RoutesText.ToolTip = (@('近一小时 · 估算资源耗时和直接双认证降分') + $tips) -join [Environment]::NewLine
                }
            } catch { }
        } elseif ($line -match '^\s*\[V23-STATS\]') {
            $items = foreach ($key in $RouteNames.Keys) {
                $seeds = [regex]::Match($line, $key + '_seeds[^0-9]+(\d+)')
                $polish = [regex]::Match($line, $key + '_polish[^0-9]+(\d+)')
                if ($seeds.Success -and $polish.Success) {
                    '{0} {1}/{2}' -f $RouteNames[$key], $polish.Groups[1].Value, $seeds.Groups[1].Value
                }
            }
            if ($items) { $script:LastStats = '送精修 / 候选    ' + ($items -join '    ') }
        }
    }
    $RoutesText.Text = if ($script:LastStats) { $script:LastStats } else { '实时求解日志' }
}

function Get-ExternalGpuSolverPid([switch]$Force) {
    $now = [DateTime]::UtcNow
    if (-not $Force -and ($now - $script:LastExtCheck).TotalSeconds -lt 6.0) {
        return $script:ExternalGpuPid
    }
    $script:LastExtCheck = $now
    $found = $null
    try {
        # Exclude ONLY our own managed desktop solver process tree (NOT arbitrary processes inside $RootDir!)
        $ownPids = @{}
        $info = Get-SolverProcessInfo
        if ($null -ne $info) {
            if ($info.SupPid -gt 0) { $ownPids[[int]$info.SupPid] = $true }
            if ($info.RunPid -gt 0) { $ownPids[[int]$info.RunPid] = $true }
        }
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue
        foreach ($pr in $procs) {
            $pidVal = [int]$pr.ProcessId
            $ppidVal = [int]$pr.ParentProcessId
            if ($ownPids.ContainsKey($pidVal) -or $ownPids.ContainsKey($ppidVal)) { continue }
            $cl = [string]$pr.CommandLine
            if (-not $cl) { continue }
            # Ignore pure-CPU multiprocessing spawn workers
            if ($cl -match 'multiprocessing\.spawn') { continue }
            # Detect ANY competing Squares GPU research or standalone solver process (even in the same $RootDir!)
            if (
                ($cl -match '_5090\.py\b') -or
                ($cl -match 'gpu_(engine|alm_lbfgs|ecmc|equivariant)\w*\.py\b') -or
                ($cl -match 'run\.py["'']?\s+(both|gpu|v18)\b')
            ) {
                $found = $pidVal
                break
            }
        }
    } catch {}
    $script:ExternalGpuPid = $found
    return $found
}

function Set-BadgeStyle([string]$text, [string]$bg, [string]$border, [string]$fg) {
    $conv = New-Object System.Windows.Media.BrushConverter
    $StatusText.Text         = $text
    $StatusBadge.Background  = $conv.ConvertFromString($bg)
    $StatusBadge.BorderBrush = $conv.ConvertFromString($border)
    $StatusText.Foreground   = $conv.ConvertFromString($fg)
}

function Update-Dashboard {
    $conv = New-Object System.Windows.Media.BrushConverter

    # 1. Check solver running state + external RTX 5090 research job
    $info = Get-SolverProcessInfo
    $isRunning = ($null -ne $info)
    $night = Get-OvernightStatus
    $timed = $isRunning -and ($night.supervisor_pid -eq $info.SupPid) -and ($night.solver_pid -eq $info.RunPid)
    $sessionBase = $BaselineVal
    $scoreLabel = '较 v23 基线降低'
    $QueueText.Text = ''
    foreach ($ctrl in @($TargetInput,$ModeBoth,$ModeGpu,$ModeCpu)) { $ctrl.IsEnabled = -not $isRunning }
    if ($isRunning) {
        if ($info.Target) { $TargetInput.Text = $info.Target }
        switch ($info.Mode) {
            'gpu' { $ModeGpu.IsChecked = $true }
            'cpu' { $ModeCpu.IsChecked = $true }
            default { $ModeBoth.IsChecked = $true }
        }
        $SessionText.Text = '持续运行 · 达标或手动停止时结束'
        $QueueText.Text = (@($script:LastRoute,$script:LastQueue) | Where-Object { $_ }) -join '  ·  '
        if ($timed -and $night.deadline) {
            $end = [DateTimeOffset]::Parse([string]$night.deadline).ToLocalTime()
            $remaining = [Math]::Max(0.0, ($end - [DateTimeOffset]::Now).TotalMinutes)
            $SessionText.Text = '过夜任务 · {0:MM-dd HH:mm} 开始收尾 · 剩余 {1:N0} 分钟' -f $end, [Math]::Ceiling($remaining)
            if ($night.baseline.worse) {
                $sessionBase = [decimal]$night.baseline.worse
                $scoreLabel = '本夜降低'
            }
        }
        if ($timed -and $night.status -eq 'verifying') {
            Set-BadgeStyle "● 正在双认证" "#11243A" "#1F6FEB" "#58A6FF"
            $SessionText.Text = '正在核验最终成绩与文件哈希'
            $BtnStart.IsEnabled = $false
            $BtnStop.IsEnabled = $false
        } elseif ($script:StoppingRequested -or (Test-Path $StopFile) -or (Test-Path $AltStopFile) -or ($timed -and $night.status -eq 'stopping')) {
            Set-BadgeStyle "● 正在安全保存并停止..." "#2D220D" "#D29922" "#E3B341"
            $BtnStart.IsEnabled = $false
            $BtnStop.IsEnabled  = $false
        } else {
            $mlabel = switch ($info.Mode) { 'gpu' { '仅 GPU' } 'cpu' { '仅 CPU' } default { 'GPU + CPU' } }
            Set-BadgeStyle "● 正在计算 ($mlabel)" "#11243A" "#1F6FEB" "#58A6FF"
            $BtnStart.IsEnabled = $false
            $BtnStop.IsEnabled  = $true
        }
    } else {
        $script:StoppingRequested = $false
        $SessionText.Text = switch ($night.status) {
            'completed' { '上次过夜任务已完成 · 双认证通过' }
            'failed' { '上次过夜任务异常退出，请查看日志' }
            'manual_stop' { '上次过夜任务已手动停止' }
            default { '就绪 · 启动后持续运行，直至达标或手动停止' }
        }
        $extPid = Get-ExternalGpuSolverPid
        if ($null -ne $extPid) {
            Set-BadgeStyle "● 外部研究引擎运行中 (RTX 5090)" "#2D220D" "#D29922" "#E3B341"
        } else {
            Set-BadgeStyle "● 已停止 · 显卡空闲" "#162A22" "#238636" "#3FB950"
        }
        $BtnStart.IsEnabled = $true
        $BtnStop.IsEnabled  = $false
    }

    # 2. Best dual-certified score (strict valid == [1000, 1000])
    try {
        $bestScore = [decimal]::MaxValue
        $bestFile  = $null
        Get-ChildItem -Path $RootDir -Filter 'optimized-*.csv' -ErrorAction SilentlyContinue | ForEach-Object {
            $jf = [System.IO.Path]::ChangeExtension($_.FullName, '.json')
            if (Test-Path $jf) {
                $meta = Get-Content $jf -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($meta.valid -and $meta.valid.Count -ge 2 -and [int]$meta.valid[0] -eq 1000 -and [int]$meta.valid[1] -eq 1000) {
                    if ($meta.scores.Count -ne 2) { return }
                    $sMax = [Math]::Max([decimal]$meta.scores[0], [decimal]$meta.scores[1])
                    if ($sMax -lt $bestScore) {
                        $bestScore = $sMax
                        $bestFile  = $_.FullName
                    }
                }
            }
        }
        if ($bestFile) {
            $script:CurrentBestCsv = $bestFile
            $ScoreText.Text = $bestScore.ToString('F12')
            $ScoreText.ToolTip = [string]$bestScore
            $drop = $sessionBase - $bestScore
            $ScoreSubText.Text = "{0} {1:F9}" -f $scoreLabel, $drop

            $tgt = 22.00
            [void][double]::TryParse($TargetInput.Text.Trim(), [ref]$tgt)
            $rem = $bestScore - $tgt
            if ($rem -le 0) {
                $GapText.Text = "🎉 已达标！"
                $GapText.Foreground = $conv.ConvertFromString('#3FB950')
                $GoalProgress.Value = 100
            } else {
                $GapText.Text = "还差 {0:F6}" -f $rem
                $GapText.Foreground = $conv.ConvertFromString('#F0F6FC')
                $span = [Math]::Max(1e-6, $BaselineVal - $tgt)
                $pct  = [Math]::Max(0.0, [Math]::Min(100.0, 100.0 * ($BaselineVal - $bestScore) / $span))
                $GoalProgress.Value = $pct
            }
        }
    } catch {}

    # 3. Learner state & archives
    try {
        $ep = 0
        if (Test-Path $StateFile) {
            $st = Get-Content $StateFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $ep = [int]$st.episodes
        }
        $elCount = (Get-ChildItem -Path (Join-Path $RootDir '.elite_archive') -Filter 'n_*.npz' -ErrorAction SilentlyContinue).Count
        $msCount = (Get-ChildItem -Path $ResultsDir -Filter 'optimized-*.csv' -ErrorAction SilentlyContinue).Count
        $EpText.Text = "{0} 轮" -f $ep
        $ArchiveText.Text = "精英库: {0} 组  |  里程碑: {1} 份" -f $elCount, $msCount
    } catch {}
}

function Poll-GpuNonBlocking {
    $conv = New-Object System.Windows.Media.BrushConverter
    if ($null -ne $script:SmiProc) {
        if ($script:SmiProc.HasExited) {
            try {
                $out = $script:SmiProc.StandardOutput.ReadToEnd().Trim()
                if ($out) {
                    $parts = $out.Split(',')
                    if ($parts.Count -ge 4) {
                        $temp = [double]$parts[0].Trim()
                        $util = $parts[1].Trim()
                        $memU = $parts[2].Trim()
                        $memT = $parts[3].Trim()
                        $GpuTempText.Text = "{0:F1}°C  |  {1}%" -f $temp, $util
                        $GpuVramText.Text = "显存: {0} / {1} MiB" -f $memU, $memT
                        if ($temp -ge 72.0) { $GpuTempText.Foreground = $conv.ConvertFromString('#F85149') }
                        elseif ($temp -ge 65.0) { $GpuTempText.Foreground = $conv.ConvertFromString('#E3B341') }
                        else { $GpuTempText.Foreground = $conv.ConvertFromString('#3FB950') }
                    }
                }
            } catch {}
            try { $script:SmiProc.Dispose() } catch {}
            $script:SmiProc = $null
        }
        return
    }
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = 'nvidia-smi'
        $psi.Arguments = '--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -i 0'
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.CreateNoWindow = $true
        $script:SmiProc = [System.Diagnostics.Process]::Start($psi)
    } catch {
        $GpuTempText.Text = "未检测到 GPU"
    }
}

function Tail-SolverLog {
    if (-not (Test-Path $LogFile)) { return }
    try {
        $fs = New-Object System.IO.FileStream($LogFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            if ($fs.Length -lt $script:LastLogPos) { $script:LastLogPos = 0L }
            if ($fs.Length -eq $script:LastLogPos) { return }
            if ($script:LastLogPos -eq 0L -and $fs.Length -gt 28672) {
                $fs.Seek($fs.Length - 28672, [System.IO.SeekOrigin]::Begin) | Out-Null
            } else {
                $fs.Seek($script:LastLogPos, [System.IO.SeekOrigin]::Begin) | Out-Null
            }
            $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
            $chunk = $sr.ReadToEnd()
            $script:LastLogPos = $fs.Position
            if ($chunk) {
                Update-RouteSummary $chunk
                $LogBox.AppendText($chunk)
                if ($LogBox.Text.Length -gt 65000) {
                    $LogBox.Text = $LogBox.Text.Substring($LogBox.Text.Length - 48000)
                }
                if ($ChkAutoScroll.IsChecked) {
                    $LogBox.ScrollToEnd()
                }
            }
        } finally {
            $fs.Close()
        }
    } catch {}
}

function Sync-ResearchBoard {
    if (-not (Test-Path $SyncPy)) {
        $FooterText.Text = "未找到同步脚本 sync_from_research.py"
        return
    }
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $PythonExe
        $psi.Arguments = "-I -B -X utf8 -u `"$SyncPy`""
        $psi.WorkingDirectory = $RootDir
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.CreateNoWindow = $true
        $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
        $proc = [System.Diagnostics.Process]::Start($psi)
        $out = $proc.StandardOutput.ReadToEnd().Trim()
        $proc.WaitForExit(15000) | Out-Null
        if ($out) {
            $res = $out | ConvertFrom-Json
            $msg = [string]$res.message
            $FooterText.Text = "[同步] $msg (缓存 +$($res.added_cache), 精英 +$($res.updated_elites))"
            $LogBox.AppendText("`r`n[$(Get-Date -Format 'HH:mm:ss')] 同步研究板: $msg (缓存 +$($res.added_cache), 精英 +$($res.updated_elites))`r`n")
            if ($ChkAutoScroll.IsChecked) { $LogBox.ScrollToEnd() }
        }
        Update-Dashboard
    } catch {
        $FooterText.Text = "同步失败: $($_.Exception.Message)"
    }
}

function Start-Solver([switch]$FromShortcut) {
    $info = Get-SolverProcessInfo
    if ($null -ne $info) { return }

    $mode = Get-SelectedMode
    $tgtStr = $TargetInput.Text.Trim()
    $tgtVal = 22.00
    if (-not [double]::TryParse($tgtStr, [ref]$tgtVal)) {
        $tgtStr = '22.00'
        $TargetInput.Text = '22.00'
    }

    # Protect active external RTX 5090 research job from VRAM collision
    $extPid = Get-ExternalGpuSolverPid -Force
    if ($null -ne $extPid -and $mode -ne 'cpu') {
        if ($FromShortcut) {
            $FooterText.Text = "检测到外部 RTX 5090 研究引擎 (PID=$extPid) 正在运行，已自动跳过重复占用显卡"
            $LogBox.AppendText("`r`n[v23.2 安全保护] 检测到后台 RTX 5090 研究引擎 (PID=$extPid) 正在运行；已避免双开冲突。可随时点击「🔄 同步研究板」查看最新成绩，或切换「仅 CPU 模式」。`r`n")
            if ($ChkAutoScroll.IsChecked) { $LogBox.ScrollToEnd() }
            return
        }
        $ans = [System.Windows.MessageBox]::Show(
            "检测到外部研究会话的 RTX 5090 引擎 (PID=$extPid) 正在后台运行！`n`n同时启动两个 GPU 引擎可能导致显存竞争。`n建议选择「仅 CPU 模式 (不占显卡)」或等后台研究任务结束后再启动 GPU。`n`n仍要强行启动本窗口的 GPU 求解器吗？",
            "RTX 5090 占用保护",
            [System.Windows.MessageBoxButton]::YesNo,
            [System.Windows.MessageBoxImage]::Warning
        )
        if ($ans -ne [System.Windows.MessageBoxResult]::Yes) {
            return
        }
    }

    if (-not $FromShortcut) { Save-AppSettings $mode $tgtStr }

    $script:StoppingRequested = $false
    if ($FromShortcut) {
        if (Test-BlockShortcutStart) { return }
    } else {
        Remove-Item $StopFile -ErrorAction SilentlyContinue
    }

    if (Test-Path -LiteralPath $AltStopFile) {
        $FooterText.Text = '检测到 STOP_CODEX.txt，已暂停启动'
        return
    }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PythonW
    $psi.EnvironmentVariables['SQUARES_V23_REQUIRED'] = '1'
    $psi.Arguments = "-I -B -X utf8 -u `"$WorkerPy`" $mode $tgtStr"
    $psi.WorkingDirectory = $RootDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    [void][System.Diagnostics.Process]::Start($psi)

    $FooterText.Text = "正在启动 v23.2 离线求解器 (mode=$mode, target=$tgtStr) · 可随时点击「安全停止」释放显卡"
    Set-BadgeStyle "● 正在启动..." "#11243A" "#1F6FEB" "#58A6FF"
    $BtnStart.IsEnabled = $false
    $BtnStop.IsEnabled  = $true
}

function Stop-SolverGracefully {
    if (-not $BtnStop.IsEnabled -or $null -eq (Get-SolverProcessInfo)) { return }
    $script:StoppingRequested = $true
    Set-Content -Path $StopFile -Value "stop requested by desktop app $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
    $FooterText.Text = "已发送停止信号，等待当前任务保存进度并退出。"
    Update-Dashboard
}

# Button handlers
$BtnStart.Add_Click({ Start-Solver })
$BtnStop.Add_Click({ Stop-SolverGracefully })
$BtnSyncResearch.Add_Click({ Sync-ResearchBoard })
$BtnOpenResults.Add_Click({
    if (-not (Test-Path $ResultsDir)) { New-Item -ItemType Directory -Path $ResultsDir | Out-Null }
    Start-Process explorer.exe "`"$ResultsDir`""
})
$BtnOpenBest.Add_Click({
    if ($script:CurrentBestCsv -and (Test-Path $script:CurrentBestCsv)) {
        Start-Process explorer.exe "/select,`"$($script:CurrentBestCsv)`""
    } else {
        Start-Process explorer.exe "`"$RootDir`""
    }
})
$BtnClearLog.Add_Click({ $LogBox.Clear() })

# Window Closing confirmation if running
$window.Add_Closing({
    param($sender, $e)
    $info = Get-SolverProcessInfo
    if ($null -ne $info -and $BtnStop.IsEnabled) {
        $res = [System.Windows.MessageBox]::Show(
            "求解器正在后台计算中！`n`n点击「是」：先安全停止求解器并释放显卡，然后关闭窗口（去打游戏选这个）`n点击「否」：仅关闭窗口，求解器继续在后台挂机计算`n点击「取消」：留在当前窗口",
            "Squares 离线求解器 v23.2",
            [System.Windows.MessageBoxButton]::YesNoCancel,
            [System.Windows.MessageBoxImage]::Question
        )
        if ($res -eq [System.Windows.MessageBoxResult]::Cancel) {
            $e.Cancel = $true
            return
        }
        if ($res -eq [System.Windows.MessageBoxResult]::Yes) {
            Stop-SolverGracefully
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Milliseconds 300
                if ($null -eq (Get-SolverProcessInfo)) { break }
            }
        }
    }
})

# Main UI timer (400ms log tail, every 2s dashboard & GPU refresh)
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(400)
$timer.Add_Tick({
    $script:TickCount++
    Tail-SolverLog
    if (($script:TickCount % 5) -eq 1) {
        Update-Dashboard
        Poll-GpuNonBlocking
    }
})

$skipAutoStart = Test-BlockShortcutStart
if (-not (Test-Path $LogFile)) {
    $LogBox.Text = "[Squares 离线求解器 v23.2] 点击「开始离线计算」启动搜索。点击「安全停止」保存进度并退出。`r`n"
} else {
    Tail-SolverLog
}
Update-Dashboard
Poll-GpuNonBlocking
$timer.Start()
if ($StartBoth -and -not $skipAutoStart -and -not (Test-BlockShortcutStart)) {
    $ModeBoth.IsChecked = $true
    $TargetInput.Text = '22.00'
    Start-Solver -FromShortcut
}

try {
    [void]$window.ShowDialog()
} finally {
    $timer.Stop()
    if ($null -ne $script:SmiProc) { try { $script:SmiProc.Dispose() } catch {} }
    try { $mutex.ReleaseMutex(); $mutex.Dispose() } catch {}
}
