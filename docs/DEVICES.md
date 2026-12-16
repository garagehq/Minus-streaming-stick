# Streaming Devices and Wi-Fi Setup

Remote control of the streaming device (for skipping ads and autonomous mode) and the Wi-Fi setup hotspot.

## Streaming Device Configuration

Minus supports multiple streaming device types with device-specific remote control:

**Supported Devices:**
| Device | Protocol | Status |
|--------|----------|--------|
| Fire TV | ADB over WiFi | Full support |
| Roku | ECP (External Control Protocol) | Full support |
| Google TV / Android TV | ADB over WiFi | Full support |
| Apple TV | MRP/AirPlay | Coming soon |
| Generic | None | Ad blocking only |

**Web UI Setup:**
The Remote tab provides a device selector where users can:
1. Select their streaming device type
2. Follow device-specific setup instructions
3. Scan for devices on the network (Fire TV, Roku, Google TV)
4. Manually enter device IP address
5. Connect and control their device

**Device Configuration Persistence:**
- Configuration stored in `~/.minus_device_config.json`
- Persists device type, IP address, and setup state
- Survives service restarts

**API Endpoints:**
- `GET /api/device/config` - Get current configuration
- `GET /api/device/types` - List available device types
- `POST /api/device/select` - Select a device type
- `POST /api/device/ip` - Set device IP address
- `POST /api/device/setup-complete` - Mark setup complete
- `POST /api/device/reset` - Reset configuration

**Roku API Endpoints:**
- `GET /api/roku/status` - Connection status and device info
- `GET /api/roku/discover` - Scan network via SSDP multicast
- `POST /api/roku/connect` - Connect to Roku by IP
- `POST /api/roku/command` - Send remote command
- `POST /api/roku/launch/<app>` - Launch app (youtube, netflix, etc.)

**Roku Features:**
- Discovery via SSDP multicast
- ECP commands over HTTP to port 8060
- Control mode detection (Limited vs Full)
- Supports all navigation, media, and volume controls
- App launching: YouTube, Netflix, Prime, Disney+, Hulu, Plex, HBO, Peacock

**Fire TV API Endpoints:**
- `GET /api/firetv/status` - Connection status
- `GET /api/firetv/scan` - Scan network for Fire TV devices
- `POST /api/firetv/connect` - Connect to Fire TV by IP
- `POST /api/firetv/command` - Send remote command

**Google TV / Android TV API Endpoints:**
- `GET /api/googletv/status` - Connection status
- `GET /api/googletv/scan` - Scan network for devices (port 5555)
- `POST /api/googletv/connect` - Connect by IP:PORT (Wireless debugging uses dynamic port)
- `POST /api/googletv/command` - Send remote command (includes `assistant` for Google Assistant)

**Google TV Setup Notes:**
- Uses "Wireless debugging" (not USB debugging) for network ADB
- Settings > System > Developer options > Wireless debugging
- Shows IP:PORT on TV screen when enabled (e.g., 192.168.1.100:37421)
- Enter the full IP:PORT in web UI Remote tab
- First connection requires approving the ADB dialog on TV

## Fire TV Remote Control

Minus can control Fire TV devices over WiFi via ADB for ad skipping and playback control.

**Auto-setup:** Fire TV is automatically discovered and connected 5 seconds after Minus starts. First-time connection requires approving the ADB authorization dialog on the TV screen (OCR detects when it appears). ADB keys are saved for future connections.

**Features:**
- Auto-discovery of Fire TV devices on local network
- Verification that discovered device is actually a Fire TV
- ADB key generation and persistent storage for pairing
- Auto-reconnect on connection drops
- Full remote control: play, pause, select, back, d-pad, etc.
- Async-compatible interface

**Requirements:**
- Fire TV must have ADB debugging enabled
- First connection requires approving RSA key on TV screen
- Both devices must be on the same WiFi network

**Enabling ADB on Fire TV:** Settings > My Fire TV > Developer Options > ADB Debugging ON (enable Dev Options first via About > click device name 7x)

**Testing:** `python3 test_fire_tv.py [--setup|--interactive|--scan|IP]`

**Commands:** Navigation (up/down/left/right/select/back/home), Media (play/pause), Volume, Power

**Usage:** `quick_connect()` → `skip_ad()` / `go_back()` → `disconnect()`

**Setup States:** `idle` → `scanning` → `waiting_adb_enable` → `waiting_auth` → `connected`

## Google TV / Android TV Remote Control

Minus can control Google TV and Android TV devices over WiFi via ADB's Wireless debugging feature.

**Setup Flow:**
1. Select "Google TV / Android TV" in the Remote tab
2. On-screen overlay guides you through enabling Wireless debugging
3. Enter the IP:PORT shown on your TV's Wireless debugging screen
4. Approve the connection dialog on your TV

**Key Differences from Fire TV:**
- Uses "Wireless debugging" instead of "ADB debugging" (USB debugging)
- Dynamic port (not fixed 5555) - must enter IP:PORT format
- Found in Developer options after enabling developer mode

**Enabling Wireless Debugging:**
1. Settings > System > About > click Build number 7 times
2. Go back to System > Developer options
3. Turn ON "Wireless debugging"
4. Note the IP address and port shown on screen

**Commands:** Same as Fire TV plus `assistant` for Google Assistant button

**Setup States:** Same as Fire TV: `idle` → `scanning` → `waiting_adb_enable` → `waiting_auth` → `connected`

## Wi-Fi captive portal

Minus includes a WiFi captive portal system for easy network configuration when no WiFi is connected.

**How it works:**
1. If WiFi disconnects for 30+ seconds, Minus creates a "Minus" hotspot AP
2. Users connect to the hotspot and get redirected to a setup page
3. Setup page shows available networks with signal strength
4. User selects network and enters password
5. Minus connects and stops the AP automatically
6. **Auto-recovery:** while a *monitor-started* AP is up, every 2 min (env `MINUS_WIFI_AP_RECONNECT_INTERVAL`, exponential backoff to 15 min on failed attempts) the monitor bounce-scans and, if a saved network is visible, reconnects to it — so a transient router outage can't strand the box on its own hotspot. Skipped while any client is on the portal or when the AP was started manually via the web UI. See *AP mode was a terminal state* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).

**Hotspot Configuration:**
- **SSID:** `Minus`
- **Password:** `minus123`
- **IP:** `10.42.0.1`
- **Band:** 2.4GHz (802.11 b/g)

**Captive Portal Detection:**
The portal supports automatic detection on mobile devices:
- `GET /generate_204` - Android captive portal check
- `GET /hotspot-detect.html` - Apple captive portal check
- `GET /connecttest.txt` - Windows captive portal check

**API Endpoints:**
- `GET /api/wifi/status` - Current connection status, AP mode state
- `GET /api/wifi/scan` - Scan for available networks
- `POST /api/wifi/connect` - Connect to a network (ssid, password)
- `POST /api/wifi/disconnect` - Disconnect from current network
- `POST /api/wifi/ap/start` - Start AP mode manually
- `POST /api/wifi/ap/stop` - Stop AP mode
- `GET /wifi-setup` - Captive portal setup page

**Settings Tab Integration:**
The Settings tab in the web UI shows:
- Current WiFi status (SSID, IP, signal strength)
- Disconnect button for current network
- Manual AP mode start/stop buttons

**Files:**
- `src/wifi_manager.py` - WiFi/AP management module
- `src/templates/wifi_setup.html` - Captive portal page
- `tests/test_wifi_portal.py` - Playwright tests (30 tests)

**Note:** The Radxa's internal WiFi antenna has limited range. For better AP coverage in production, consider using a USB WiFi adapter with external antenna.
