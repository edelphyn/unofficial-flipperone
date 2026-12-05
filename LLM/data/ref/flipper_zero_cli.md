# Flipper Zero CLI reference

Extracted from flipperzero-firmware b5c0f59 2026-12-05.

## applications/main/ibutton/ibutton_cli.c

```
Commands: ikey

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

## applications/main/infrared/infrared_cli.c

```
Commands: ir

Usage:

	ir rx [raw]

	ir tx <protocol> <address> <command>

	<command> and <address> are hex-formatted

	Available protocols:
 %s


	Raw format:

	ir tx RAW F:<frequency> DC:<duty_cycle> <sample0> <sample1>...

	Frequency (%d - %d), Duty cycle (0 - 100), max 512 samples

	ir decode <input_file> [<output_file>]

	ir universal <remote_name> <signal_name>

	ir universal list <remote_name>

	Available universal remotes:
```

## applications/main/lfrfid/lfrfid_cli.c

```
Commands: rfid

Usage:

rfid read <optional: normal | indala>         - read in ASK/PSK mode

rfid <write | emulate> <key_type> <key_data>  - write or emulate a card

rfid raw_read <ask | psk> <filename>          - read and save raw data to a file

rfid raw_emulate <filename>                   - emulate raw data (not very useful, but helps debug protocols)

rfid raw_analyze <filename>                   - outputs raw data to the cli and tries to decode it (useful for protocol development)
```

## applications/main/nfc/cli/nfc_cli.c

```
Commands: nfc
```

## applications/main/onewire/onewire_cli.c

```
Commands: onewire

Usage:

onewire search
```

## applications/main/subghz/subghz_cli.c

```
Commands: subghz

Usage:

subghz <cmd> <args>

Cmd list:

	chat <frequency:in Hz> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Chat with other Flippers

	tx <3 byte Key: in hex> <frequency: in Hz> <te: us> <repeat: count> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Transmitting key

	rx <frequency:in Hz> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Receive

	rx_raw <frequency:in Hz>	 - Receive RAW

	decode_raw <file_name: path_RAW_file>	 - Testing

	tx_from_file <file_name: path_file> <repeat: count> <device: 0 - CC1101_INT, 1 - CC1101_EXT>	 - Transmitting from file



  debug cmd:

	tx_carrier <frequency:in Hz>	 - Transmitting carrier

	rx_carrier <frequency:in Hz>	 - Receive carrier

	encrypt_keeloq <path_decrypted_file> <path_encrypted_file> <IV:16 bytes in hex>	 - Encrypt keeloq manufacture keys

	encrypt_raw <path_decrypted_file> <path_encrypted_file> <IV:16 bytes in hex>	 - Encrypt RAW data

Argument forms:
subghz chat <Frequency: in Hz> <Device: 0 - CC1101_INT, 1 - CC1101_EXT>
subghz decode_raw <file_name: path_RAW_file>
subghz rx <Frequency: in Hz>
subghz rx <Frequency: in Hz> <Device: 0 - CC1101_INT, 1 - CC1101_EXT>
subghz rx_carrier <Frequency: in Hz>
subghz tx <3 Byte Key: in hex> <Frequency: in Hz> <Te us> <Repeat count> <Device: 0 - CC1101_INT, 1 - CC1101_EXT>
subghz tx_carrier <Frequency: in Hz>
subghz tx_from_file:  <file_name: path_file> <Repeat count> <Device: 0 - CC1101_INT, 1 - CC1101_EXT>
subghz tx_from_file: <file_name: path_file> <Repeat count> <Device: 0 - CC1101_INT, 1 - CC1101_EXT>
```

## applications/services/bt/bt_cli.c

```
Commands: bt

Usage:

bt <cmd> <args>

Cmd list:

	hci_info	 - HCI info

	tx_carrier <channel:0-39> <power:0-6>	 - start tx carrier test

	rx_carrier <channel:0-39>	 - start rx carrier test

	tx_packet <channel:0-39> <pattern:0-5> <datarate:1-2>	 - start tx packet test

	rx_packet <channel:0-39> <datarate:1-2>	 - start rx packer test
```

## applications/services/cli/cli_command_gpio.c

```
Usage:

gpio <cmd> <args>

Cmd list:

	mode <pin_name> <0|1>	 - Set gpio mode: 0 - input, 1 - output

	set <pin_name> <0|1>	 - Set gpio value

	read <pin_name>	 - Read gpio value

Argument forms:
gpio mode <pin_name> <0|1>
gpio set <pin_name> <0|1>
```

## applications/services/cli/cli_main_commands.c

```
Commands: !, info, device_info, uptime, date, log, sysctl, top, free, free_blocks, echo, sleep, vibro, led, gpio, i2c

Usage:

sysctl <cmd> <args>

Cmd list:

	debug <0|1>	 - Enable or disable system debug

	heap_track <none|main|tree|all>	 - Set heap allocation tracking mode

	heap_track <none|main>	 - Set heap allocation tracking mode

Argument forms:
info <device|power|power_debug>
led <r|g|b|bl> <0-255>
sleep [<0-...>[<ms|s|m|h>]]
sysctl debug <1|0>
sysctl heap_track <none|main|tree|all>
vibro <1|0>
```

## applications/services/cli/commands/buzzer.c

```
Commands: buzzer

Argument forms:
buzzer <freq|note>
buzzer freq <freq_hz> [<0-...>[<ms|s|m|h>]]
buzzer note <note> [<0-...>[<ms|s|m|h>]]
```

## applications/services/cli/commands/hello_world.c

```
Commands: hello_world
```

## applications/services/cli/commands/neofetch.c

```
Commands: neofetch
```

## applications/services/cli/commands/subshell_demo.c

```
Commands: subcommand, subshell_demo
```

## applications/services/crypto/crypto_cli.c

```
Commands: crypto

Usage:

crypto <cmd> <args>

Cmd list:

	encrypt <key_slot:int> <iv:hex>	 - Using key from secure enclave and IV encrypt plain text with AES256CBC and encode to hex

	decrypt <key_slot:int> <iv:hex>	 - Using key from secure enclave and IV decrypt hex encoded encrypted with AES256CBC data to plain text

	has_key <key_slot:int>	 - Check if secure enclave has key in slot

	store_key <key_slot:int> <key_type:str> <key_size:int> <key_data:hex>	 - Store key in secure enclave. !!! NON-REVERSABLE OPERATION - READ MANUAL FIRST !!!
```

## applications/services/input/input.c

```
Commands: input
```

## applications/services/input/input_cli.c

```
Usage:

input <cmd> <args>

Cmd list:

	dump			 - dump input events

	send <key> <type>	 - send input event

Invalid arguments. Usage:

	input send <key> <type>

		 <key>	 - one of 'up', 'down', 'left', 'right', 'back', 'ok'

		 <type>	 - one of 'press', 'release', 'short', 'long'
```

## applications/services/loader/loader_cli.c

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

## applications/services/power/power_cli.c

```
Commands: power

Usage:

power <cmd> <args>

Cmd list:

	off	 - shutdown power

	reboot	 - reboot

	reboot2dfu	 - reboot to dfu bootloader

	5v <0 or 1>	 - enable or disable 5v ext

	3v3 <0 or 1>	 - enable or disable 3v3 ext

Argument forms:
power_ext <1|0>
power_otg <1|0>
```

## applications/services/rpc/rpc.c

```
Commands: start_rpc_session
```

## applications/services/storage/storage_cli.c

```
Commands: storage, factory_reset

Usage:

storage <cmd> <path> <args>

The path must start with /int or /ext

Cmd list:

	%s%s - %s
```

## applications/system/js_app/js_app.c

```
Commands: js
```

## applications/system/updater/cli/updater_cli.c

```
Commands: update
```

## NFC (applications/main/nfc/cli/commands)

Syntax: nfc <command> [<action>] [keys]. Actions are listed before the command that owns them; a command whose only action has its own name takes no action word.

```
action apdu: Send APDU data to iso14443_4a, iso14443_4b or iso15693_3
    -p|--protocol <value> (optional): set protocol (4a, 4b, 15) directly, otherwise autodetected
    -d|--data <value> (required): apdu payloads in format p1 p2 p3
=> command: nfc apdu
action dump: Dump tag to .nfc file
    -k|--key <value> (optional): key to path auth in protocols which requires it
    -p|--protocol <value> (optional): desired protocol
    -f|--file <value> (optional): path to new file
    -t|--timeout <value> (optional): timeout value in milliseconds
=> command: nfc dump
action info: Get basic information about the card
action rdbl: Read block from ultralight card
    -b|--block <value> (required): desired block number
action wrbl: Write block to ultralight card
    -b|--block <value> (required): desired block number
    -d|--data <value> (required): new data for block
=> command: nfc mfu  Mifare Ultralight specific commands
action emulate: Emulate .nfc file content
    -f|--file <value> (required): path to new file
=> command: nfc emulate
action scanner: Detect tag type
=> command: nfc scanner
action raw: Sends raw bytes using different protocols
    -t|-- <value> (optional): timeout in fc
    -k|-- (optional): keep signal field ON after receive
    -c|-- (optional): calculate and append CRC
    -s|-- (optional): Select on FieldOn
    -p|--protocol <value> (required): desired protocol. Possible values: 14a, iso14a, 14b, iso14b, 15, felica
    -d|--data <value> (required): Raw bytes to send in HEX format
=> command: nfc raw
```
