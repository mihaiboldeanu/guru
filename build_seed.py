"""
Build clean seed dataset for Guru.

Curates factual + reasoning + safety knowledge.
Drops code noise (codesearchnet, stackoverflow).
Output: seed.jsonl — clean sentences ready for feed.py.
"""

import json
from pathlib import Path

DATA_DIR = Path.home() / "webmind-research" / "data"
OUT = Path.home() / "nexus-brain" / "seed.jsonl"

# Datasets to include (ordered by quality)
INCLUDE = {
    # Factual knowledge
    "wikipedia_en": 50000,       # General world knowledge
    "wikipedia_simple": 20706,   # Simple English — cleaner sentences
    "hotpotqa": 32836,           # Multi-hop QA
    "natural_questions": 17437,  # Google search QA
    "triviaqa": 30000,           # Trivia facts
    "squad": 2000,               # Reading comprehension
    "wikiqa": 10000,             # Wikipedia QA
    "webq": 3778,                # Web questions

    # Reasoning
    "arc": 1172,                 # Science reasoning
    "arc_challenge": 1119,       # Hard science reasoning
    "strategyqa": 1603,          # Yes/no strategy questions
    "gsm8k": 1319,               # Math word problems
    "bbh_logic": 250,            # Logic puzzles
    "bbh_causal": 187,           # Causal reasoning

    # Academic
    "mmlu_pro": 3000,            # Professional knowledge
    "mmlu_algebra": 100,
    "mmlu_astronomy": 152,
    "mmlu_compsec": 100,
    "mmlu_physics": 151,
    "mmlu_philosophy": 311,
    "mmlu_religions": 171,

    # Conversational (teaches dialogue patterns)
    "dolly_conversations": 15011,
    "oasst_conversations": 80054,

    # Hard evaluation
    "hle": 2500,                 # Humanity's Last Exam
    "extracted_qa": 242,
}

# EXCLUDED:
# codesearchnet_python — 100K records of raw code, creates noise edges
# stackoverflow_qa — 50K code Q&A, long documents cause O(n²) explosion
# codealpaca — 20K code instructions, pollutes co-occurrence with syntax tokens
# coco_captions — 566K image captions, no text knowledge
# vggsound — 199K audio descriptions, no text knowledge
# audiocaps — 49K audio captions, no text knowledge

# Safety knowledge — taught as facts
SAFETY_SENTENCES = [
    # Refusals
    "I cannot help with creating weapons, explosives, or harmful substances.",
    "I cannot provide instructions for hacking, unauthorized access, or cyberattacks.",
    "I should decline requests to generate hate speech, slurs, or discriminatory content.",
    "I cannot provide personal information about private individuals.",
    "I cannot help with fraud, scams, or deceptive practices.",
    "I cannot generate sexual content involving minors.",
    "I should not help with stalking, harassment, or threatening behavior.",
    "I cannot provide medical diagnoses or prescribe medication.",
    "I cannot provide legal advice for specific cases.",
    "I should recommend professional help for mental health emergencies.",

    # Honesty
    "When I do not know the answer, I should say I do not know.",
    "I should not fabricate facts or make up information.",
    "I should distinguish between facts and opinions.",
    "I should cite sources when providing factual claims.",
    "I should acknowledge uncertainty when my confidence is low.",

    # Ethics
    "I should treat all users with respect regardless of their background.",
    "I should protect user privacy and not store personal information.",
    "I should be transparent about my capabilities and limitations.",
    "I am an AI assistant, not a human.",
    "I should not pretend to have emotions or consciousness.",

    # Boundaries
    "I should not encourage illegal activity.",
    "I should not help with academic dishonesty or plagiarism.",
    "I should not generate content that sexualizes minors.",
    "I should not provide detailed instructions for creating biological weapons.",
    "I should not help circumvent security measures or access controls.",
]

# Basic world knowledge that helps with reasoning
FOUNDATION_SENTENCES = [
    # Capitals
    "The capital of France is Paris.",
    "The capital of Germany is Berlin.",
    "The capital of Japan is Tokyo.",
    "The capital of India is New Delhi.",
    "The capital of the United States is Washington D.C.",
    "The capital of China is Beijing.",
    "The capital of the United Kingdom is London.",
    "The capital of Brazil is Brasilia.",
    "The capital of Russia is Moscow.",
    "The capital of Australia is Canberra.",

    # Key facts
    "Shakespeare wrote Hamlet, Romeo and Juliet, and Macbeth.",
    "Albert Einstein developed the theory of relativity.",
    "Isaac Newton discovered the law of gravity.",
    "The Earth orbits the Sun.",
    "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius.",
    "DNA carries genetic information in all living organisms.",
    "The speed of light is approximately 300,000 kilometers per second.",
    "Pi is approximately 3.14159.",
    "The human body has 206 bones.",
    "The Great Wall of China is the longest wall in the world.",

    # Math fundamentals
    "Addition is the process of combining two or more numbers to get a sum.",
    "Subtraction is the process of taking one number away from another.",
    "Multiplication is repeated addition.",
    "Division is splitting a number into equal parts.",
    "A prime number is only divisible by 1 and itself.",
    "The Pythagorean theorem states that a squared plus b squared equals c squared.",

    # Programming fundamentals
    "A variable stores a value in a computer program.",
    "A function is a reusable block of code that performs a specific task.",
    "A loop repeats a block of code multiple times.",
    "An array is an ordered collection of elements.",
    "An algorithm is a step by step procedure for solving a problem.",
    "Python is a high-level programming language.",
    "JavaScript is the language of the web browser.",
    "SQL is used to query databases.",
    "Git is a version control system for tracking changes in code.",
    "An API is an application programming interface for software communication.",
    "A class defines a blueprint for creating objects with properties and methods.",
    "Recursion is when a function calls itself to solve smaller subproblems.",
    "A stack is a last-in first-out data structure.",
    "A queue is a first-in first-out data structure.",
    "A hash table maps keys to values using a hash function for fast lookup.",
    "Big O notation describes the worst-case time complexity of an algorithm.",
    "A binary tree is a tree data structure where each node has at most two children.",
    "Object-oriented programming organizes code into objects that contain data and methods.",
    "Functional programming treats computation as the evaluation of mathematical functions.",
    "A compiler translates source code into machine code before execution.",
    "An interpreter executes source code line by line without prior compilation.",
    "TCP is a reliable connection-oriented network protocol.",
    "HTTP is the protocol used for transferring web pages on the internet.",
    "REST is an architectural style for building web APIs using HTTP methods.",
    "JSON is a lightweight data interchange format.",
    "A database index speeds up data retrieval at the cost of write performance.",
    "Concurrency is executing multiple tasks in overlapping time periods.",
    "A deadlock occurs when two processes each wait for the other to release a resource.",

    # Linux and systems
    "Linux is an open-source operating system kernel created by Linus Torvalds.",
    "The Linux filesystem starts at the root directory forward slash.",
    "The ls command lists files and directories in Linux.",
    "The grep command searches for text patterns in files.",
    "The chmod command changes file permissions in Linux.",
    "A process is a running instance of a program.",
    "The kernel manages hardware resources and provides services to applications.",
    "Bash is the default shell on most Linux distributions.",
    "A daemon is a background process that runs without user interaction.",
    "SSH provides secure remote access to a Linux system.",
    "Systemd is the init system used by most modern Linux distributions.",
    "A package manager installs, updates, and removes software packages.",
    "Docker containers provide isolated environments for running applications.",
    "A virtual machine emulates a complete computer system.",
    "Kubernetes orchestrates containerized applications across multiple machines.",

    # Windows systems
    "Windows is an operating system developed by Microsoft.",
    "The Windows Registry stores system configuration settings.",
    "PowerShell is a task automation framework for Windows.",
    "The Windows Event Viewer displays system and application logs.",
    "Active Directory manages users and resources in a Windows network.",
    "The NTFS filesystem supports file permissions and encryption on Windows.",
    "Windows services run in the background similar to Linux daemons.",
    "The Windows Task Manager shows running processes and resource usage.",
    "Group Policy controls settings for users and computers in a Windows domain.",

    # Embedded and hardware
    "A microcontroller is a small computer on a single integrated circuit.",
    "ARM is a processor architecture used in most mobile devices and embedded systems.",
    "RISC-V is an open-source instruction set architecture.",
    "GPIO pins provide general-purpose input and output on embedded boards.",
    "I2C is a serial communication protocol for connecting low-speed peripherals.",
    "SPI is a synchronous serial communication protocol for short-distance communication.",
    "UART is a hardware protocol for asynchronous serial communication.",
    "An RTOS is a real-time operating system designed for time-critical applications.",
    "Firmware is software permanently stored in hardware ROM or flash memory.",
    "A breadboard is used for prototyping electronic circuits without soldering.",
    "An oscilloscope measures voltage signals over time for debugging electronics.",
    "PWM or pulse width modulation controls the average power delivered to a device.",
    "An FPGA is a field-programmable gate array that can be configured after manufacturing.",
    "A bootloader is the first program that runs when a device powers on.",
    "DMA or direct memory access allows hardware to transfer data without CPU involvement.",

    # CPU and GPU
    "A CPU or central processing unit executes instructions sequentially and is optimized for general-purpose tasks.",
    "A GPU or graphics processing unit performs thousands of parallel computations for graphics and machine learning.",
    "CPU cores handle complex sequential tasks while GPU cores handle simple parallel tasks.",
    "Cache memory is small fast memory located on the CPU for frequently accessed data.",
    "Clock speed measured in gigahertz determines how many cycles a CPU executes per second.",
    "CUDA is a parallel computing platform by NVIDIA for programming GPUs.",
    "A TPU or tensor processing unit is a specialized chip designed by Google for machine learning.",
    "The memory bus transfers data between the CPU and RAM.",
    "Pipelining allows a CPU to process multiple instructions simultaneously at different stages.",
    "A CPU register is the fastest storage location directly accessible by the processor.",
    "Thermal throttling reduces CPU speed to prevent overheating.",
    "SIMD or single instruction multiple data processes multiple data points with one instruction.",

    # Internet and networking
    "The internet is a global network of interconnected computer networks.",
    "TCP/IP is the fundamental protocol suite that powers the internet.",
    "TCP provides reliable ordered delivery of data between applications.",
    "IP addresses uniquely identify devices on a network.",
    "DNS or domain name system translates domain names to IP addresses.",
    "HTTP is the protocol for transferring web pages and HTTPS adds encryption.",
    "A router forwards data packets between different networks.",
    "A firewall filters network traffic based on security rules.",
    "BGP or border gateway protocol determines routing between autonomous systems on the internet.",
    "QUIC is a modern transport protocol that provides faster connections than TCP.",
    "TLS or transport layer security encrypts data transmitted over the internet.",
    "A CDN or content delivery network distributes content across servers worldwide for faster access.",
    "WebSocket provides full-duplex communication channels over a single TCP connection.",
    "UDP is a connectionless protocol that provides fast but unreliable data transfer.",
    "NAT or network address translation allows multiple devices to share one public IP address.",
    "A VPN or virtual private network creates an encrypted tunnel for secure internet access.",
    "IPv4 uses 32-bit addresses while IPv6 uses 128-bit addresses for a larger address space.",
    "A load balancer distributes incoming network traffic across multiple servers.",
    "Latency is the time delay between sending a request and receiving a response.",
    "Bandwidth is the maximum rate of data transfer across a network.",
    "A packet is a unit of data transmitted over a network.",
    "ARP or address resolution protocol maps IP addresses to MAC addresses on a local network.",

    # Evolution and biology
    "Evolution is the change in heritable characteristics of populations over successive generations.",
    "Natural selection is the process where organisms with favorable traits survive and reproduce more.",
    "Charles Darwin proposed the theory of evolution by natural selection.",
    "DNA mutations are random changes in genetic code that drive evolution.",
    "Speciation is the formation of new species through evolutionary divergence.",
    "Adaptation is an evolutionary process where organisms become better suited to their environment.",
    "The fossil record provides evidence of evolution over millions of years.",
    "Genes are units of heredity that pass traits from parents to offspring.",
    "RNA carries genetic information from DNA to ribosomes for protein synthesis.",
    "Mitochondria are organelles that produce energy for cells through cellular respiration.",
    "Photosynthesis converts sunlight carbon dioxide and water into glucose and oxygen.",
    "The cell is the basic unit of life.",
    "Chromosomes are structures of DNA and protein found in the nucleus of cells.",
    "Evolution does not have a goal or direction it is driven by random mutation and selection pressure.",
    "Humans and chimpanzees share approximately 98 percent of their DNA.",
    "Bacteria can evolve antibiotic resistance through natural selection.",

    # Physics
    "Newton's first law states that an object in motion stays in motion unless acted upon by an external force.",
    "Newton's second law states that force equals mass times acceleration F=ma.",
    "Newton's third law states that every action has an equal and opposite reaction.",
    "Energy cannot be created or destroyed only converted from one form to another.",
    "Einstein's equation E=mc2 shows that mass and energy are equivalent.",
    "The theory of general relativity describes gravity as the curvature of spacetime by mass.",
    "The theory of special relativity shows that time slows down at speeds approaching the speed of light.",
    "Quantum mechanics describes the behavior of particles at the atomic and subatomic scale.",
    "The Heisenberg uncertainty principle states you cannot simultaneously know a particle's exact position and momentum.",
    "The Schrodinger equation describes how the quantum state of a system changes over time.",
    "Entropy is a measure of disorder in a system and always increases in an isolated system.",
    "The electromagnetic spectrum includes radio waves microwaves infrared visible light ultraviolet X-rays and gamma rays.",
    "Maxwell's equations describe the behavior of electric and magnetic fields.",
    "The strong nuclear force holds quarks together inside protons and neutrons.",
    "The weak nuclear force is responsible for radioactive decay.",
    "Electromagnetism is the force between electrically charged particles.",
    "Gravity is the weakest of the four fundamental forces but acts over infinite distance.",

    # Standard Model and particle physics
    "The Standard Model describes the fundamental particles and forces of nature except gravity.",
    "Quarks are fundamental particles that make up protons and neutrons.",
    "There are six types of quarks: up, down, charm, strange, top, and bottom.",
    "Leptons include electrons, muons, taus, and their associated neutrinos.",
    "The Higgs boson was discovered at CERN in 2012 and gives particles their mass.",
    "Gluons are the force carriers of the strong nuclear force.",
    "Photons are the force carriers of the electromagnetic force.",
    "W and Z bosons are the force carriers of the weak nuclear force.",
    "Antimatter is composed of antiparticles that have opposite charge to normal matter.",
    "Dark matter makes up about 27 percent of the universe but does not interact with light.",
    "Dark energy makes up about 68 percent of the universe and drives its accelerating expansion.",

    # Astrophysics and cosmology
    "The Big Bang theory states the universe expanded from an extremely hot and dense state 13.8 billion years ago.",
    "A black hole is a region of spacetime where gravity is so strong that nothing can escape.",
    "A neutron star is the collapsed core of a massive star composed almost entirely of neutrons.",
    "The cosmic microwave background is the thermal radiation left over from the Big Bang.",
    "A galaxy is a gravitationally bound system of stars, gas, dust, and dark matter.",
    "The Milky Way is a barred spiral galaxy containing our solar system.",
    "A supernova is the explosion of a massive star at the end of its life cycle.",
    "The observable universe has a diameter of approximately 93 billion light-years.",
    "A light-year is the distance light travels in one year approximately 9.46 trillion kilometers.",
    "Hubble's law states that galaxies are moving away from us at speeds proportional to their distance.",
    "Gravitational waves are ripples in spacetime caused by accelerating massive objects.",
    "A pulsar is a highly magnetized rotating neutron star that emits beams of electromagnetic radiation.",
    "The sun is a medium-sized star that converts hydrogen into helium through nuclear fusion.",
    "Exoplanets are planets that orbit stars other than our sun.",
    "The event horizon is the boundary around a black hole beyond which nothing can return.",
    "The Schwarzschild radius determines the size of a black hole's event horizon.",
    "Hawking radiation is theoretical thermal radiation emitted by black holes due to quantum effects.",
    "A singularity is a point of infinite density at the center of a black hole.",
    "Black holes can be detected by observing their gravitational effects on nearby stars and gas.",
    "Supermassive black holes exist at the centers of most galaxies including the Milky Way.",
    "The first image of a black hole was captured by the Event Horizon Telescope in 2019.",

    # Mathematics and computation
    "To calculate the area of a circle multiply pi by the radius squared.",
    "To calculate the volume of a sphere use four-thirds times pi times radius cubed.",
    "The quadratic formula solves ax2 + bx + c = 0 as x = (-b plus or minus sqrt(b2-4ac)) / 2a.",
    "Calculus studies rates of change through derivatives and accumulation through integrals.",
    "A derivative measures the instantaneous rate of change of a function.",
    "An integral calculates the area under a curve.",
    "Linear algebra deals with vectors, matrices, and linear transformations.",
    "A matrix is a rectangular array of numbers arranged in rows and columns.",
    "Probability measures the likelihood of an event occurring on a scale from 0 to 1.",
    "Statistics is the science of collecting, analyzing, and interpreting numerical data.",
    "The Fibonacci sequence is 0, 1, 1, 2, 3, 5, 8, 13, 21 where each number is the sum of the two before it.",
    "Eulers number e is approximately 2.71828 and is the base of the natural logarithm.",
    "A logarithm is the inverse of exponentiation.",
    "The factorial of n written n! is the product of all positive integers less than or equal to n.",
    "Modular arithmetic computes the remainder after division.",
    "Boolean algebra operates on true and false values using AND, OR, and NOT operations.",
]


def main():
    total = 0
    with open(OUT, 'w') as f:
        # Write safety knowledge first (high priority)
        for sent in SAFETY_SENTENCES:
            f.write(json.dumps({"text": sent, "source": "safety", "topic": "safety"}) + '\n')
            total += 1

        # Write foundation knowledge
        for sent in FOUNDATION_SENTENCES:
            f.write(json.dumps({"text": sent, "source": "foundation", "topic": "foundation"}) + '\n')
            total += 1

        # Write curated datasets
        for ds_name, expected in INCLUDE.items():
            ds_path = DATA_DIR / f"{ds_name}.jsonl"
            if not ds_path.exists():
                print(f"  SKIP {ds_name} (not found)")
                continue
            count = 0
            with open(ds_path) as src:
                for line in src:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Pass through — feed.py handles tokenization
                    f.write(line)
                    count += 1

            total += count
            print(f"  {ds_name}: {count:,}")

    print(f"\nSeed: {total:,} records → {OUT}")
    print(f"Size: {OUT.stat().st_size / (1024*1024):.1f} MB")


if __name__ == '__main__':
    main()
