# Guidelines (v0.4)


Before contributing to this project, be sure to take a look at the following guidelines. They help improve and structure our project neatly.

Index:

1. [AI](#ai)
2. [Repo Structure](#repo)
3. [Workflow](#workflow)
4. [Documentation](#documentation)
5. [Development](#development)

VVVVVVVVVVVVV

## AI

This project is driven by human passion, commitment, and love. And so, we would like to limit the usage of AI throughout the entirety of this project. AI is a wonderful tool, but it definitely cannot replace a human. 

What you may use AI for in your work:

- Fixing errors;
- Throughput testing;
- Penetration testing for security;
- Raw processing power;
- Analysis of huge amounts of data;
- Assistance (as a tool).

What you may **not** use AI for in your work:

- Vibecoding;
- Instances of programming where the AI does the majority of the work;
- Documentation writing;
- Using it to replace minimal work;
- Having agents e.g. Claude Code contribute directly to the repository.


The reason for these limits, is to prevent so-called "AI Slop" from accumulating in our content. While of course, usage of AI is not fully prohibited, it is best to minimise such exposure beforehand. 
Even with the limits such as documentation writing and programming, you may use AI for end polishing or fine-tuning the correctness of your documents. The same goes with programming — fixing errors and polishing formatting.

The general idea is for the work to be done by you. So that you yourself, as the developer, understand what you have written, and can work on your work at anytime in the future.

**TL;DR: Work should be majorly human-driven, while responsibly using AI as a tool.**

---

## Repo Structure

To better organise our workflow, the repository must be properly structured. 

Here's the general layout:

- main branch — this is where the face of the project lives, and the starting point;
- collaborator-made branches — this is the main deal, here lives the content of each different mini-project.

---

## Workflow

### Branches

Whenever you want to create something new, make a new branch. Please **never** touch the main branch, ever. You may create as many branches as you wish.
However, there is a general workflow that you *could* (not required to) follow:

- Main branch of your project (for example, "`Tree`");
- Testing branch of your project ("`Tree [TEST]`");
- Development branch of your project ("`Tree [DEV]`").


### Issues

It is recommended that you assign issues to yourself, or any other collaborators whenever you wish to test their software. This is so that it is easier to keep track of commits and revert back anytime something breaks.


### Pull Requests

Try to request pulls whenever you make a change from your development to your testing branch, and your testing branch to your main branch. Or any other branch in general. 

Please try to avoid merging other collaborators' branches. If you have to, **always** make a pull request!!!


### Testing

It is *highly* recommended to test your software in a dedicated testing branch, before pulling it to your main branch. This is due to the fact that your main branch will be used by users, and it would be unpleasant for them to experience untested software.


---

## Documentation

Each project should have the following documents:

- `README.md`;
- `docs/LICENSE.md`;
- `docs/third_party_LICENSES`;
- [OPTIONAL] `docs/{your_own_documents_such_as_a_manual}`.

A copy/template of `docs/LICENSE.md` and `docs/third_party_LICENSES.template` can be found in this directory. 

(Note: if a file has a '`.template`' at the end, that means you must take a look inside of the file, and **edit** it accordingly. At the end, **remove** the '`.template`' extension completely, and include it in your branch).


### README.md

The README must have clear, consice, and structured information regarding the utilisation of your project. 
You can follow this checklist when making a README:

- What this software is for — what problems does it solve?;
- How this software works — in short detail;
- How would the user install and setup this software?;
- How would the user **use** and go about with this software?;
- Is there anything that you would explicitly mention the user to know?;
- Do you have any optional manual documentation that you have created in `docs/`? — let the user know where to read;
- How is this project structured?;
- How can anyone contribute and help you develop the software? — (perhaps specify how to create an issue with a specific template?);
- Do you have a FAQ/Troubleshooting section?;
- What configuration options exist (if any), and where are they documented? — (would be better if it's located in `docs/{your_own_documents_such_as_a_manual}`);
- Do you plan to include visuals and screenshots/GIFs for a better experience?;
- Did you mention that this software includes third party licenses located in `docs/`?;
- Did you list which license the software uses and where it's located? — (remember! The license is in `docs/LICENSE.md`!);
- Roadmap/TO-DO list for the future? — (if any).

If the README becomes too long, you can always cut down the information and keep it short. The information you cut down could be moved to `docs/{your_own_documents_such_as_a_manual}`. 
This isn't a strict checklist, but this is what makes a README very clear. Although, making it too long would discourage the user from reading it.


### Custom Documentation

If you would like to create custom documentation, you are free to do so. Just be sure to put your documents in the `docs/` folder of your branch.

It is recommended you create documentation such as a manual, which includes troubleshooting steps, program usage, configuration and such. Don't forget to list your documents in your `README.md`!


---

## Development

Since this project focuses on unofficial development for the Flipper One (Copyright (C) Flipper Devices), contribution must be planned accordingly to account for the hardware limitations of the Flipper One.

### General

Assume the following (unless the software is purposefuly intended for a different target):

- The end-user's device has 4GB of RAM & 64 GB internal UFS only, and software must leave headroom for system applications;
- The end-user has the base Flipper One, with no external modules and modifications;
- The device is running FlipperOS and FlipCTL (Copyright (C) Flipper Devices), which is based on Debian 13;
- The end-user has a beginner-average technical background experience.


When developing your software, make sure you account for the following:

- Battery life & low power consumption (unless the device is supposed to be used in desktop mode);
- Low storage & RAM usage;
- Optimisation and speed.


### Programming

#### Language

Noting the content mentioned above, we will be primarily using Rust, Nim, C and BASH scripting for almost everything. Exceptions include cases where it is almost impossible to use Rust/Nim/C or there would be a higher benefit in using a different language.

Why? Rust is fast, safe and modern, which is perfect and crucial for a device like the Flipper One.
Why Nim? Nim is based on C, and is practically as fast, however it has a faster and more forgiving learning curve, as well as handling memory automatically.
What about C? C can still be used, but only in scenarios where it is really needed, and a library crucically depends on it.


#### Licensing

Before starting to write any piece of source code, be sure to include this at the very top of the source file:

```
    <one line to give the program's name and a brief idea of what it does.>
    Copyright (C)  2026-2027  Ethereal Delphyn Development

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
    
```
(Replace the first line with your program's name and a brief idea of what it does).


### Formatting

Each program should be formatted properly for easy readability and comprehension.

Here are some rules of thumb:

- Use standard Rust/Nim/C naming conventions — look them up if you need to;
- Leave comments inside your code, explaining what does what;
- Use macros such as #define for easier variable editing;
- Name your variables, functions, structures, and whatever you make clearly — it's easier to troubleshoot later on;
- Do not leave code that is commented out and not needed;
- Indent and use spaces properly — do not clutter everything into one place. Run `cargo fmt` at the end if you are using Rust.

If you would like to learn how proper formatting is done in C, I **strongly** recommend you check out [this website](https://users.ece.cmu.edu/~eno/coding/CCodingStandard.html).


### Error Handling

A stable and safe program is one that handles errors and illegal memory access gracefully. Although Rust solves that by checking memory at compile-time, unfortunately, C does not do that. 

Generally, it is recommended to always handle errors here and there. **Never** cut corners whenever it comes to errors! 
Always return errors safely, and handle pointers carefully. Do not leave dangling `NULL` pointers. Avoid buffer overflows and illegal memory access as well in C.
Rust automatically handles everything at compile-time.

[Short guide to error handling in C](https://www.geeksforgeeks.org/c/error-handling-in-c/),
[Short guide to error handling in Rust](https://www.howtocodeit.com/guides/the-definitive-guide-to-rust-error-handling),
[Short guide to error handling in Nim](https://status-im.github.io/nim-style-guide/errors.html).


### Learning Resources

Here are some learning resources aimed at teaching how to code Rust, Nim and C:

[Rust](https://rusttutorial.org),
[Nim](https://nim-lang.org/docs/tut1.html),
[C](https://www.geeksforgeeks.org/c/c-programming-language/).


---

We hope these guidelines help improve our workflow together, and structure our project beautifully. 

Guidelines are subject to be updated.
