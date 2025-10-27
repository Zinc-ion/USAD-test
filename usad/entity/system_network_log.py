from dataclasses import dataclass, field
from typing import List, Optional
from .nic_info import NicInfo


@dataclass
class SystemNetworkLog:
    logId: Optional[str] = ""
    eventId: Optional[str] = ""
    networkId: Optional[str] = 0
    nodeId: int = -1
    timestamp: int = 0
    cpuUseRatio: Optional[float] = None
    systemUseRatio: Optional[float] = None
    usedMemoryKb: Optional[int] = None
    memoryUseRatio: Optional[float] = None
    tps: Optional[int] = None
    ioReadKb: Optional[float] = None
    ioWriteKb: Optional[float] = None
    nics: List[NicInfo] = field(default_factory=list)
    totalReceivePacketsRate: Optional[int] = None
    totalTransmitPacketsRate: Optional[int] = None
    totalReceiveKbRate: Optional[float] = None
    totalTransmitKbRate: Optional[float] = None
    label: Optional[int] = None
