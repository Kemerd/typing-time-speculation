# Home network how-to

## The basics

- Router: Halcyon HX5, admin page at http://192.168.1.1. The login is in the password manager under "Router".
- Main wifi: Casey-5G (fast, use this) and Casey-2G (for the thermostat and old gadgets).
- Guest wifi: Casey-Guest.
- ISP: Fernlink, support line 0800 555 0142.

## Reserved addresses

| Device | Reserved IP |
|---|---|
| Brother printer | 192.168.1.40 |
| NAS in the basement | 192.168.1.50 |
| Thermostat | 192.168.1.61 |

To change one: router admin, then LAN, then Address Reservation, pick the
device by its MAC address and save.

## Reboot order when the internet is down

1. Unplug the modem for 30 seconds, plug it back in and wait for the cable light to go solid.
2. Unplug the router, wait 10 seconds, plug it in and wait 2 minutes.
3. Restart the printer last so it takes its reserved address.

## Turning guest wifi on

1. Open the router admin page and go to Wireless, then Guest Network.
2. Switch it on and keep "Isolate guests" ticked so visitors cannot see the NAS.
3. Set the password to something short and change it after each long stay.
