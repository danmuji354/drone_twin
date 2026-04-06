# PX4 Vendor Checkout

Place a local PX4-Autopilot checkout here when preparing SITL:

```bash
cd sim/vendor
git clone --recursive https://github.com/PX4/PX4-Autopilot.git
```

The docker-compose setup mounts this directory into the running `drone-twin`
container at `/workspace/vendor`.
