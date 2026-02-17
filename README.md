# Historical Court Multi-Agent System

## Overview

This project implements a multi-agent system using Google ADK to simulate a "historical court" analysis.

The system investigates a historical figure or event by:
- Collecting positive achievements
- Collecting criticisms or controversies
- Checking balance between both sides
- Writing a final neutral academic verdict

The workflow demonstrates the use of:
- ParallelAgent
- LoopAgent
- SequentialAgent
- Tool integration
- Shared state management

---

## Architecture

### 1. Root Agent
Name: historical_court

- Asks the user which historical figure or event to investigate
- Stores the topic in shared state
- Transfers control to the full workflow

---

### 2. Investigation Team (ParallelAgent)

Runs two agents simultaneously:

Admirer
- Uses Wikipedia tool
- Collects only positive achievements
- Stores findings in `pos_data`

Critic
- Uses Wikipedia tool
- Collects only controversies
- Stores findings in `neg_data`

---

### 3. Trial Loop (LoopAgent)

- Judge evaluates whether both sides

