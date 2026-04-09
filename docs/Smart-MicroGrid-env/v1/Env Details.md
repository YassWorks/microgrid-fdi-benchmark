09/04/26 (Yassine)

### ***Control levels***

There are three layers of control:
- **Primary control** — droop, fully local, no central unit
- **Secondary control** — a central unit corrects steady-state frequency deviations that droop alone leaves behind
- **Tertiary control** — EMS handling economic optimization and grid interaction

Note that EMS sends setpoints down while droop operates independently of price, which means the weather API and price forecast is connected to the EMS and not the DERs.

![Control architecture diagram](./assets/Pasted%20image%2020260409182539.png)

### ***Grid vs Islanded Behavior during over generation***

In **grid-connected** mode the main grid acts as a frequency sink: it absorbs over-generation passively, making the system naturally more forgiving. In **islanded** mode that buffer disappears entirely, so the same over-generation event that is "manageable" in grid-connected mode can cascade into instability. This asymmetry is directly relevant to why attacks have different severity depending on operating mode.
