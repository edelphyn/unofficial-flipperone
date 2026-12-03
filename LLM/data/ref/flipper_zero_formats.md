# Real Flipper Zero CLI output formats
Recorded from a real Flipper Zero (Momentum firmware mntm-012). Simulated results must use these formats; values (versions, names, sizes, readings) vary per device. Other firmwares (official, Unleashed, RogueMaster) use the same CLI formats with different firmware_* values. A command sent without arguments prints its usage text.

## device_info (key : value lines, identifiers replaced)
```
device_info_major             : 2
device_info_minor             : 4
hardware_model                : Flipper Zero
hardware_uid                  : <16 hex digits, unique per device>
hardware_otp_ver              : 2
hardware_timestamp            : <unix time>
hardware_ver                  : 12
hardware_target               : 7
hardware_body                 : 9
hardware_connect              : 6
hardware_display              : 1
hardware_color                : 3
hardware_region               : 4
hardware_region_provisioned   : US
hardware_name                 : <device name>
firmware_commit               : e1784e74
firmware_commit_dirty         : false
firmware_branch               : mntm-012
firmware_branch_num           : 0
firmware_version              : mntm-012
firmware_build_date           : 31-12-2025
firmware_target               : 7
firmware_api_major            : 87
firmware_api_minor            : 1
firmware_origin_fork          : Momentum
firmware_origin_git           : https://github.com/Next-Flip/Momentum-Firmware
radio_alive                   : true
radio_mode                    : Stack
radio_fus_major               : 1
radio_fus_minor               : 2
radio_fus_sub                 : 0
radio_fus_sram2b              : 16K
radio_fus_sram2a              : 0K
radio_fus_flash               : 24K
radio_stack_type              : 3
radio_stack_major             : 1
radio_stack_minor             : 20
radio_stack_sub               : 0
radio_stack_branch            : 0
radio_stack_release           : 2
radio_stack_sram2b            : 19K
radio_stack_sram2a            : 14K
radio_stack_sram1             : 0K
radio_stack_flash             : 116K
radio_ble_mac                 : <MAC>
enclave_valid_keys            : 10
enclave_valid                 : true
system_debug                  : 0
system_lock                   : 0
system_orient                 : 0
system_sleep_legacy           : 0
system_stealth                : 1
system_heap_track             : 0
system_boot                   : 0
system_locale_time            : 1
system_locale_date            : 1
system_locale_unit            : 1
system_log_level              : 0
protobuf_version_major        : 0
protobuf_version_minor        : 25
```

## info (Momentum: needs an argument)
```
info: illegal option -- 
usage: info <device|power|power_debug>
```

## storage list format (synthetic example; [D] = directory, [F] = file with size). The file names here are placeholders: NEVER reuse them, invent names that fit the user's request.
```
storage list /ext/subghz
	[D] assets
	[F] doorbell_433.sub 412b
	[F] gate_remote.sub 1204b
	[F] RAW_20260412-101533.sub 18850b
storage list /ext/nfc
	[D] assets
	[F] test_tag.nfc 1530b
Missing directory:
	Storage error: file/dir not exist
```

## Passive reads with nothing in range (stopped with Ctrl+C after the timeout)
### subghz rx 433920000 0
```
Load_keystore keeloq_mfcodes OK
Load_keystore keeloq_mfcodes_user Absent
Listening at frequency: 433919830 device: 0. Press CTRL+C to stop

Packets received 0
```
### subghz rx_raw 433920000
```
Listening at 433919830. Press CTRL+C to stop
-1073740613
```
### rfid read
```
Reading RFID...
Press Ctrl+C to abort
Reading stopped
```
### ir rx
```
Receiving  INFRARED...
Press Ctrl+C to abort
```
### ikey read
```
Reading iButton...
Press Ctrl+C to abort
```
### onewire search
```
Search started
Search finished
```
### i2c
```
Scanning external i2c on PC0(SCL)/PC1(SDA)
Clock: 100khz, 7bit address

  | 0 1 2 3 4 5 6 7 8 9 A B C D E F
--+--------------------------------
0 | - - - - - - - - - - - - - - - - 
1 | - - - - - - - - - - - - - - - - 
2 | - - - - - - - - - - - - - - - - 
3 | - - - - - - - - - - - - - - - - 
4 | - - - - - - - - - - - - - - - - 
5 | - - - - - - - - - - - - - - - - 
6 | - - - - - - - - - - - - - - - - 
7 | - - - - - - - - - - - - - - - -
```
### uptime
```
Uptime: 0h2m7s
```
### free
```
Free heap size: 142256
Total heap size: 189648
Minimum heap size: 141808
Maximum heap block: 141952
Pool free: 1092
Maximum pool block: 888
```
### power info
```
Usage:
power <cmd> <args>
Cmd list:
	off	 - shutdown power
	reboot	 - reboot
	reboot2dfu	 - reboot to dfu bootloader
	5v <0 or 1>	 - enable or disable 5v ext
```
### storage info /ext
```
Label: FLIPPER SD
Type: FAT32
31162880KiB total
29568512KiB free
03SD SL32G v8.0
SN:<serial> 02/2015
```

## Usage texts
### help
```
Available commands:
bt                            loader                        crypto                        
js                            nfc                           exit                          
input                         buzzer                        neofetch                      
echo                          log                           onewire                       
clear                         device_info                   free_blocks                   
top                           factory_reset                 uptime                        
src                           ?                             vibro                         
storage                       ikey                          !                             
start_rpc_session             power                         subshell_demo                 
i2c                           subghz                        ir                            
update                        reload_ext_cmds               hello_world                   
rfid                          sleep                         help                          
sysctl                        info                          gpio                          
date                          led                           free                          

If you added a new external command and can't see it above, run `reload_ext_cmds`
Find out more: https://docs.flipper.net/development/cli
```
### subghz
```
Usage:
subghz <cmd> <args>
Cmd list:
	chat <frequency:in Hz> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Chat with other Flippers
	tx <3 byte Key: in hex> <frequency: in Hz> <te: us> <repeat: count> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Transmitting key
	rx <frequency:in Hz> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Receive
	rx_raw <frequency:in Hz>	 - Receive RAW
	decode_raw <file_name: path_RAW_file>	 - Testing
	tx_from_file <file_name: path_file> <repeat: count> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Transmitting from file
```
### rfid
```
Usage:
rfid read <optional: normal | indala>         - read in ASK/PSK mode
rfid <write | emulate> <key_type> <key_data>  - write or emulate a card
rfid raw_read <ask | psk> <filename>          - read and save raw data to a file
rfid raw_emulate <filename>                   - emulate raw data (not very useful, but helps debug protocols)
rfid raw_analyze <filename>                   - outputs raw data to the cli and tries to decode it (useful for protocol development)
```
### ir
```
Usage:
	ir rx [raw]
	ir tx <protocol> <address> <command>
	<command> and <address> are hex-formatted
	Available protocols: NEC NECext NEC42 NEC42ext Samsung32 RC6 RC5 RC5X SIRC SIRC15 SIRC20 Kaseikyo RCA Pioneer
	Raw format:
	ir tx RAW F:<frequency> DC:<duty_cycle> <sample0> <sample1>...
	Frequency (10000 - 1000000), Duty cycle (0 - 100), max 512 samples
	ir decode <input_file> [<output_file>]
	ir universal <remote_name> <signal_name>
	ir universal list <remote_name>
	Available universal remotes: ac audio bluray_dvd digital_sign fans leds monitor projectors tv
```
### ikey
```
Usage:
ikey read
ikey emulate <key_type> <key_data>
ikey write Dallas <key_data>
	<key_type> choose from:
	Dallas (8 bytes key_data)
	Cyfral (2 bytes key_data)
	Metakom (4 bytes key_data), must contain correct parity
	<key_data> are hex-formatted
```
### onewire
```
Usage:
onewire search
```
### storage
```
Usage:
storage <cmd> <path> <args>
The path must start with /int or /ext
Cmd list:
	write_chunk	 - read data from cli and append it to file, <args> should contain how many bytes you want to write
	read_chunks	 - read data from file and print file size and content to cli, <args> should contain how many bytes you want to read in block
	list		 - list files and dirs
	md5		 - md5 hash of the file
	stat		 - info about file or dir
	info		 - get FS info
	tree		 - list files and dirs, recursive
	read		 - read text from file and print file size and content to cli
	write		 - read text from cli and append it to file, stops by ctrl+c
	copy		 - copy file to new file, <args> must contain new path
	remove		 - delete the file or directory
	rename		 - move file to new file, <args> must contain new path
	migrate		 - move folder to new path, renaming duplicates by adding numbers to the end
	mkdir		 - creates a new directory
	timestamp	 - last modification timestamp
	extract		 - extract tar archive to destination
	format		 - format filesystem
```
### gpio
```
Usage:
gpio <cmd> <args>
Cmd list:
	mode <pin_name> <0|1>	 - Set gpio mode: 0 - input, 1 - output
	set <pin_name> <0|1>	 - Set gpio value
	read <pin_name>	 - Read gpio value
```
### loader
```
Usage:
loader <cmd> <args>
Cmd list:
	list	 - List available applications
	open <Application Name:string>	 - Open application by name
	info	 - Show loader state
	close	 - Close the current application
	signal <signal:number> [arg:hex]	 - Send a signal with an optional argument
```
### power
```
Usage:
power <cmd> <args>
Cmd list:
	off	 - shutdown power
	reboot	 - reboot
	reboot2dfu	 - reboot to dfu bootloader
	5v <0 or 1>	 - enable or disable 5v ext
```
### bt
```
Usage:
bt <cmd> <args>
Cmd list:
	hci_info	 - HCI info
```
### crypto
```
Usage:
crypto <cmd> <args>
Cmd list:
	encrypt <key_slot:int> <iv:hex>	 - Using key from secure enclave and IV encrypt plain text with AES256CBC and encode to hex
	decrypt <key_slot:int> <iv:hex>	 - Using key from secure enclave and IV decrypt hex encoded encrypted with AES256CBC data to plain text
	has_key <key_slot:int>	 - Check if secure enclave has key in slot
	store_key <key_slot:int> <key_type:str> <key_size:int> <key_data:hex>	 - Store key in secure enclave. !!! NON-REVERSIBLE OPERATION - READ MANUAL FIRST !!!
```
### js
```
Usage:
js <path>
```
### input
```
Usage:
input <cmd> <args>
Cmd list:
	dump			 - dump input events
	keyboard		 - use keyboard feedback to control flipper
	send <key> <type>	 - send input event
```
### nfc
nfc with no arguments opens an interactive NFC shell (prints an ASCII-art banner); subcommands: nfc scanner, nfc apdu, nfc mfu ..., nfc mfc ...
