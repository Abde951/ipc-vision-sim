import asyncio
import logging

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PLC] %(message)s")

# Holding Registers (addresses 0..7):
# HR 0: last_decision       (1 = OK, 2 = NOK)
# HR 1: eject_trigger       (1 = request ejection, PLC consumer resets to 0 after acting)
# HR 2: ok_count            (uint16 wrapping counter)
# HR 3: nok_count           (uint16 wrapping counter)
# HR 4: last_score_x1000    (e.g. 0.9504 -> 950)
# HR 5: last_total_ms       (integer ms)
# HR 6: queue_depth         (current backlog in vision_engine)
# HR 7: dropped_count       (frames dropped due to backpressure)


async def eject_consumer_loop(server: ModbusTcpServer, device_id: int = 0) -> None:
    """Simulates a physical ejector reacting to HR[1] == 1 and clearing it."""
    while True:
        await asyncio.sleep(0.1)
        # Function code 3 = Read Holding Registers
        hr_values = await server.async_getValues(device_id, 3, address=0, count=8)
        if not hr_values or len(hr_values) < 4:
            continue
        eject_cmd = hr_values[1]
        if eject_cmd == 1:
            nok_total = hr_values[3]
            logging.warning(f"EJECTOR ACTUATED for NOK piece! (total NOK={nok_total})")
            await server.async_setValues(device_id, 3, address=1, values=[0])


async def main() -> None:
    # id=0 responds to any unit/device ID; SimData defines 20 holding registers starting at 0
    device = SimDevice(
        id=0,
        simdata=[SimData(address=0, count=20, values=0, datatype=DataType.UINT16)],
    )
    server = ModbusTcpServer(context=device, address=("127.0.0.1", 5020))

    logging.info("Starting simulated Modbus TCP PLC on 127.0.0.1:5020")
    await asyncio.gather(
        server.serve_forever(),
        eject_consumer_loop(server, device_id=0),
    )


if __name__ == "__main__":
    asyncio.run(main())
