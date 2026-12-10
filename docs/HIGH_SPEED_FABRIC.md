# High-Speed Ethernet Fabric Guide (`25G+ TB5 NIC` / `25GbE–100GbE` NICs)

This guide covers configuring `25GbE–100GbE` Ethernet NICs between an Apple Silicon Mac (e.g., Mac Studio with a ConnectX-5/6/7 PCIe NIC inside a Thunderbolt 5 enclosure such as an **OWC Mercury Helios 5S** on macOS `26.0+` / `27.0+`) and a Linux NVIDIA Blackwell CUDA host (direct point-to-point or via a `25G–400G` switch such as a **MikroTik CRS812-8DS-2DQ-2DDQ**).

> **Honest throughput disclosure (`25G+ TB5 NIC`):** Even when a QSFP28 ConnectX-5/6/7 transceiver links physically at `100GBase-CR4`, a Mac behind a Thunderbolt 5 PCIe Gen4×4 enclosure (`64 Gb/s` raw PCIe ceiling) running macOS `AppleEthernetMLX5` DriverKit (`MTU 2034` ceiling) sustains **`~21–28.5 Gbps` (`~2.6–3.5 GB/s`)** single-stream TCP — not `100 Gbps` wire rate. HybridAFD cards use the compact label **`25G+ TB5 NIC`** to reflect real end-to-end Mac throughput honestly while documenting the full hardware and DriverKit ceiling here.

Every example below uses RFC 5737 documentation addresses (`203.0.113.0/30`); substitute your own private point-to-point or dedicated fabric VLAN subnet.

> **Read-only local verification:** Run `./hybridafd tune --check-fabric` (or `./hybridafd tune --check-fabric --iface <enX|enp...> --json`) on either macOS or Linux at any time. It never runs `sudo`, never modifies OS state, and prints exact copy-paste remediation commands for any misconfigured cable, MTU, coalescing, ring buffer, or `sysctl` setting.

---

## 1. Architecture & Expected Ceilings

| Fabric Path | Link Class (`--link-class`) | Typical `8 KB` TCP RTT | Sustained Single-Stream TCP | Notes |
|---|---|---:|---:|---|
| **Linux ↔ Mac (`25G+ TB5 NIC`: ConnectX-5/6/7 via TB5 PCIe)** | `tb5_pcie_100gbe` | `~133 µs` (`< 150 µs` ping) | `~21–28.5 Gbps` (`~2.6–3.5 GB/s`) | Bounded by Thunderbolt 5 PCIe Gen4×4 (`64 Gbps` raw) and macOS `AppleEthernetMLX5` DriverKit userspace CPU ceiling (`MTU 2034` max), not QSFP28 wire rate. |
| **Linux ↔ Linux / Native PCIe `100GbE`** | `100gbe` | `~60 µs` | `~88–94 Gbps` (`~11.0 GB/s`) | Kernel `mlx5_core` with `MTU 9000` jumbo frames. |
| **Native PCIe `25GbE` (SFP28)** | `25gbe` | `~95 µs` | `~22–24 Gbps` (`~2.7–3.0 GB/s`) | Direct SFP28 DAC or `25GbE` switch port (`MTU 9000` or `1500`). |

### Why `1× 25G+ TB5 NIC + 4× TB5 RDMA` Works Well for `2× Mac` `EP=2`

On `2× Mac Studio` `EP=2` (`DeepSeek-V4.1-Flash`), pairing **one `25G+ TB5 NIC` link (ConnectX-5 over TB5 PCIe)** between the GPU host and Rank 0 Mac with **`4×` Thunderbolt 5 RDMA** between Rank 0 and Rank 1 Macs combines two structural advantages:

1. **Lower wire latency & higher ingress bandwidth:** A single ConnectX-5 link over TB5 PCIe delivers `~133 µs` ping RTT and `~21–28.5 Gbps` (`~2.6–3.5 GB/s`) sustained TCP throughput into Rank 0 — roughly `2.5×` the bandwidth of `10GbE` — keeping prefill and high-concurrency decode off the wire bottleneck.
2. **Single reduced `BF16` return payload:** With `4× 80 Gbps` TB5 RDMA between the two Macs (`--link-topology single_100gbe`), the workers reduce expert outputs locally over RDMA and return a single lossless `BF16` tensor to the GPU coordinator (unlike `dual_10gbe_striped`, where both Mac ranks transmit unreduced `FP32` partials for exact host-side reduction).

Launch CLI aliases map cleanly onto the `AFD_PROTO_VERSION = 1` wire contract while preserving honest telemetry in `./hybridafd monitor`:

```bash
# Single-link 100GbE (1-Mac or 2-Mac EP=2 with TB5 RDMA):
--link-topology single_100gbe

# Dual-link 100GbE / 25GbE striped (2-Mac EP=2 without TB5 cables):
--link-topology dual_100gbe_striped
--link-topology dual_25gbe_striped
```

---

## 2. Apple Silicon Mac Setup (macOS `26.0+` / `27.0+`)

### 2.1 Built-In Driver (`AppleEthernetMLX5`)

macOS `26.0+` ships with the built-in **`com.apple.DriverKit-AppleEthernetMLX5`** driver supporting NVIDIA/Mellanox **ConnectX-5 / ConnectX-6 / ConnectX-7** PCIe NICs inside Thunderbolt 5 PCIe enclosures (such as the **OWC Mercury Helios 5S**). **Install zero external third-party kexts or drivers.**

Verify the NIC enumerated under `AppleEthernetMLX5`:

```bash
ioreg -r -c AppleEthernetMLX5 -d 4 | grep -E 'AppleEthernetMLX5|BSD Name|IOMaxPacketSize'
```

### 2.2 Trap #1: Verify Thunderbolt 5 `80 Gb/s` (Not Accidental `40 Gb/s` TB4/USB4 Cable)

An unlabeled Thunderbolt 4 or USB4 cable physically fits a Thunderbolt 5 enclosure like the OWC Mercury Helios 5S, but silently negotiates **`40 Gb/s`** PCIe tunneling instead of **`80 Gb/s`**, halving PCIe Gen4 x4 headroom and adding bridge latency.

Always check the live negotiated Thunderbolt link speed and cable E-marker rating:

```bash
system_profiler SPThunderboltDataType | grep -iE 'Device Name|Vendor Name|Mode|Speed'
```

- **Expected:** `Up to 80 Gb/s` (Thunderbolt 5 / USB4 v2 passive `80 Gbps / 240W` certified cable).
- **Red flag:** `Up to 40 Gb/s` on a Helios 5S or USB4 v2 enclosure — swap the cable before tuning anything else. `./hybridafd tune --check-fabric` automatically detects and flags this mismatch.

### 2.3 Trap #2: Static IP with Blank Gateway (`en0` Keeps LAN/Internet)

Configure the high-speed fabric interface (`enX`) on a dedicated subnet with **no default router/gateway** so normal LAN and internet routing stays untouched on `en0`:

```bash
# Identify the macOS Network Service name matching your enX BSD interface:
networksetup -listallhardwareports

# Assign static IPv4 + subnet mask, leaving the router/gateway argument empty (""):
sudo networksetup -setmanual "<Service Name>" 203.0.113.2 255.255.255.252 ""
```

Confirm the link negotiated `100GBase-CR4` (or `25GBase`) and is `active`:

```bash
ifconfig en12
```

### 2.4 Trap #3: `AppleEthernetMLX5` Hard MTU Ceiling (`2034`, NOT `9000`)

`com.apple.DriverKit-AppleEthernetMLX5` enforces a hard maximum MTU of **`2034` bytes**. Attempting `sudo networksetup -setMTU en12 9000` or `sudo ifconfig en12 mtu 9000` fails immediately with **`EINVAL`** (`Invalid argument`).

Set the interface to the exact DriverKit ceiling:

```bash
sudo networksetup -setMTU en12 2034
```

> **Mixed MTU (`2034` Mac ↔ `9000` Linux jumbo switch) is valid:** When the Linux host shares a `9000`-byte jumbo switch (for example, `100G–400G` storage or inter-GPU traffic on a MikroTik CRS812), leave Linux at `MTU 9000` and Mac at `MTU 2034`. TCP SYN **MSS clamping** automatically negotiates safe segment sizes (`MSS 1994` on IPv4) in both directions without fragmentation, and FabricTune's `check_link_health` explicitly recognizes `2034 <-> >= 2034` as healthy.

### 2.5 macOS TCP `sysctl` & Metal Wired Memory Tuning

Stock macOS socket caps (`kern.ipc.maxsockbuf` / `delayed_ack`) throttle `25GbE–100GbE` TCP bursts and add ACK delay tail spikes. Apply the recommended runtime values:

```bash
sudo sysctl -w kern.ipc.maxsockbuf=33554432
sudo sysctl -w net.inet.tcp.sendspace=4194304
sudo sysctl -w net.inet.tcp.recvspace=4194304
sudo sysctl -w net.inet.tcp.autosndbufmax=33554432
sudo sysctl -w net.inet.tcp.autorcvbufmax=33554432
sudo sysctl -w net.inet.tcp.delayed_ack=0
sudo sysctl iogpu.wired_limit_mb=0
```

#### Optional Reboot Persistence (macOS LaunchDaemon)

To re-apply the `sysctl` values and MTU automatically at boot, install `/Library/LaunchDaemons/com.hybridafd.fabric-sysctl.plist` (replace `en12` with your interface name):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.hybridafd.fabric-sysctl</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string>
    <string>-c</string>
    <string>/usr/sbin/sysctl -w kern.ipc.maxsockbuf=33554432 net.inet.tcp.sendspace=4194304 net.inet.tcp.recvspace=4194304 net.inet.tcp.autosndbufmax=33554432 net.inet.tcp.autorcvbufmax=33554432 net.inet.tcp.delayed_ack=0 iogpu.wired_limit_mb=0 &amp;&amp; /usr/sbin/networksetup -setMTU en12 2034</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
```

Load it once with:

```bash
sudo chown root:wheel /Library/LaunchDaemons/com.hybridafd.fabric-sysctl.plist
sudo chmod 644 /Library/LaunchDaemons/com.hybridafd.fabric-sysctl.plist
sudo launchctl bootstrap system /Library/LaunchDaemons/com.hybridafd.fabric-sysctl.plist
```

### 2.6 Single-Port DriverKit CPU Ceiling

Because `AppleEthernetMLX5` runs as a macOS DriverKit userspace service rather than an in-kernel RDMA stack, single-stream TCP throughput plateaus around **`21–28.5 Gbps` (`~2.6–3.5 GB/s`)** with **`~133 µs` ICMP ping RTT** even on a `100GBase-CR4` link. This is expected and healthy — HybridAFD decode sends small `4–64 KiB` BF16 activation frames where `~133 µs` RTT and `> 20 Gbps` burst bandwidth keep wire overhead far below Metal MoE compute.

---

## 3. Linux CUDA Host Setup

### 3.1 Persistent Static IP via `netplan` (No Gateway)

Create `/etc/netplan/60-hybridafd-fabric.yaml` (replace `enp1s0f0np0` with your ConnectX-5/6/7 interface name):

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses:
        - 203.0.113.1/30
      # Use mtu: 9000 on shared jumbo 100G/400G switches (TCP MSS clamping pairs cleanly
      # with macOS MTU 2034), or mtu: 2034 / 1500 on a dedicated point-to-point link.
      mtu: 9000
```

Apply cleanly:

```bash
sudo chmod 600 /etc/netplan/60-hybridafd-fabric.yaml
sudo netplan apply
```

### 3.2 Disable Interrupt Coalescing & Enlarge Ring Buffers (`ethtool`)

Stock `mlx5_core` enables adaptive interrupt coalescing (`Adaptive RX: on TX: on`, `rx-usecs > 0`) and small `1024`-entry rings, adding `20–80 µs` of artificial RTT jitter on every AFD RPC round-trip.

Apply immediately:

```bash
sudo ethtool -C enp1s0f0np0 adaptive-rx off adaptive-tx off rx-usecs 0 tx-usecs 0
sudo ethtool -G enp1s0f0np0 rx 4096 tx 4096
```

#### Persist Across Reboots (`systemd` Oneshot Service)

Create `/etc/systemd/system/hybridafd-nic-tune.service`:

```ini
[Unit]
Description=HybridAFD Low-Latency NIC Coalescing & Ring Tuning
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/sbin/ethtool -C enp1s0f0np0 adaptive-rx off adaptive-tx off rx-usecs 0 tx-usecs 0
ExecStart=/usr/sbin/ethtool -G enp1s0f0np0 rx 4096 tx 4096
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

Enable it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now hybridafd-nic-tune.service
```

### 3.3 Kernel TCP & Socket `sysctl` Tuning

Create `/etc/sysctl.d/99-hybridafd-fabric.conf`:

```ini
# 32 MiB socket and TCP auto-tuning buffers for 25GbE-100GbE bursts
net.core.rmem_max = 33554432
net.core.wmem_max = 33554432
net.ipv4.tcp_rmem = 4096 1048576 33554432
net.ipv4.tcp_wmem = 4096 1048576 33554432

# Prevent ingress drops during grouped prefill bursts and trim socket wake latency
net.core.netdev_max_backlog = 250000
net.core.busy_poll = 50
```

Apply without rebooting:

```bash
sudo sysctl --system
```

### 3.4 Docker Notes (`--cap-add=NET_ADMIN`)

When running the Linux coordinator container with `--network host` and explicit NIC pinning (`--nic0-iface` / `SO_BINDTODEVICE`), pass **`--cap-add=NET_ADMIN`** so the container can bind sockets directly to the high-speed fabric interface without falling back to the default route:

```bash
docker run --gpus all --network host --cap-add=NET_ADMIN ...
```

---

## 4. Switch, Cabling & Physical-Layer Traps

### 4.1 Passive DAC vs. PAM4 AOC/ACC on NRZ-Only ConnectX-5

- **ConnectX-5 is NRZ-only (`25G × 4 = 100GBase-CR4`):** Always use **passive QSFP28 `100G` DAC** cables (or `100GBase-SR4` NRZ optical transceivers) for `0.5–3 m` runs, or passive QSFP56 cables explicitly rated for backward-compatible `4×25G` NRZ mode.
- **Avoid PAM4-only `100G/200G/400G` AOC/ACC cables on ConnectX-5:** Single-lane `100G` PAM4 optics/cables (`100GBASE-DR1` / `400GBASE-DR4` without `4×25G` NRZ breakout support) will fail to link on ConnectX-5.
- **Switch port speed & FEC (e.g., MikroTik `CRS812-8DS-2DQ-2DDQ`):**
  - On `100GBase-CR4` passive DACs, ConnectX-5 expects **`RS-FEC` (`CL91` / `fec91`)** when auto-negotiation is enabled.
  - If a port stays `no-link` on RouterOS / SwOS, verify the switch port is set to `100G-baseCR4` (or `25G-baseCR` for SFP28) with `fec-mode=fec91` and `auto-negotiation=yes` (or force matching `fec91` on both ends if using an older passive DAC whose EEPROM omits FEC advertisement).
  - On `400G` QSFP-DD switch ports broken out to `4×100G`, verify the breakout mode is `4×100G` NRZ/CR4 compatible (or plug ConnectX-5 directly into a native `100G` QSFP28 port on the CRS812).

### 4.2 End-to-End Verification & Target Sanity Numbers

1. **Read-only local OS/NIC audit** (run on BOTH the Mac and Linux host):

```bash
./hybridafd tune --check-fabric
```

2. **Don't-Fragment (DF) MTU path verification at exact macOS `2034` ceiling** (`2006` ICMP payload + `20` IPv4 header + `8` ICMP header = `2034` bytes):

```bash
# On macOS (to Linux peer 203.0.113.1):
ping -c 5 -D -s 2006 203.0.113.1

# On Linux (to Mac peer 203.0.113.2):
ping -c 5 -M do -s 2006 203.0.113.2
```

   - **Expected:** `0% packet loss` with `2006`-byte DF payloads. Sending `-s 2007` (`2035` bytes) should fail with `Message too long` on macOS, confirming `2034` is active end-to-end.

3. **Target live sanity numbers** (via `./hybridafd tune --worker 203.0.113.2:29950 --dry-run` or `iperf3` / `netperf`):
   - **ICMP ping RTT (p50):** **`< 150 µs`** (typically `~130–145 µs` on Mac TB5 PCIe ConnectX-5 ↔ Linux; `~55–65 µs` native PCIe `100GbE`).
   - **Single-stream TCP throughput:** **`> 20 Gbps`** (`~21–28.5 Gbps` on macOS `AppleEthernetMLX5`; `> 85 Gbps` native Linux-to-Linux `100GbE`).
   - **macOS swap & wired limit:** `0.00 MB` swap, `iogpu.wired_limit_mb = 0`.
