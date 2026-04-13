09/04/26 (Yassine)

*"You can't simulate what you don't understand." - Claude*

Gymnasium is the baseline here, it's a maintained fork of OpenAI Gym.

Microgrids are gaining popularity due to the increase in reneawable energy usage and the need of a sustainable reliable 24/7 energy output. The main purpose of one is to balance load and demand.

Smart grids have evolved a lot over the years and gained a lot of depth on so many levels. We cannot model everything so we'll have to make a few assumptions and take decisions that will shape the characteristics of our microgrid system. This will affect flexibility but we'll make sure the code is easliy extensible to remedy that.

### Key decisions

1. Will we model AC/DC/Hybrid architectures in our environment?

No, for the central unit this is irrelevant. We will essentially collapse voltage regulations and AC/DC converters into a simple "souce X provided Y power at timestamp Z" which is enough for our case. The environment simulation will essentially be architecture-agnostic. Though fluctuations and noise will be modeled regardless of source type.

Note that this will prevent us to model realistic penalty signals that touch the physical layer like issuing a penalty if converter capacity was exceeded for example but it's a tradeoff we're willing to accept for this level.

2. Will we model DERs (Distributed Energy Resources) and Droop$^2$?

The short answer is yes, but there's nuance.
"Distributed" in DERs isn't implying the same distribution in software distributed systems. In software terms, the big emphasis is the communication and syncing of these difference services, or "resources" in our case. But here's it's actually the opposite, we **want the services to operate autonomous in a standalone way, without relying on a central unit to give out signals beyond setpoints$^1$** and that's the point of distributing them, we wish to dodge failures caused by miscommunication or failures in transit. But this exposes a massive attack vector that we'll exploit later on. Since DERs trust blindly their local measurements, they can be attacked separately without alerting the other components.

In grid-connected mode especially, many real systems have **telemetry flowing back up** $\rightarrow$ DERs report their actual output to the EMS for monitoring. This upward channel is itself an attack vector (false telemetry = FDI from below) that we can attack as well.

Also, a successful attack on the EMS propagates downward into droop controllers that execute corrupted setpoints **autonomously, at speed, without validation.** The autonomy designed to protect against communication failures becomes a damage amplifier under adversarial conditions.

That's 3 attack vectors off the top of my head and there's more.

$[1]:$ setpoints are the measurements or the signals given out by the central EMS (Energy Management System) or microgrid controller (if there exists one) to the distributed resources. And it's a one way communication in a tree fashion.

$[2]:$ Droop control is a specific programmed mathematical rule used inside power generators. As the demand for power increases in the network, the rule dictates that the generator must automatically lower (or "droop") its output proportionally. By following this rule, multiple generators connected to the same network can adjust their outputs simultaneously to meet the demand.

3. Are we modling the degradation of the ESS (Energy Storage Systems)

This can be useful if there exists an attack vector that shortens their lifespan or damages them permanently. But we'll leave this out for now.

4. Are we modeling the internal ML systems that the EMS uses as input?

We model forecasting modules as EMS inputs since they represent a realistic and direct attack surface through external data sources. Full training pipeline poisoning is acknowledged as a threat but scoped out due to its depth as an independent research problem.
