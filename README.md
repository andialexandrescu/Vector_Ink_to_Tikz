# Vector_Ink_to_Tikz

This repository aims to reconstruct the structure of a digitally handwritten page and translate it into an LaTeX/TikZ representation.

The finetuning is done on OneNote pages which consist of two formats: .pdf and .inkml

### Defining the core problem

The goal of this project is to develop a pipeline capable of converting digitally handwritten OneNote pages into their equivalent LaTeX and more specifically TikZ representations. TikZ goes beyond a normal LaTeX representation since it is able to organize formulas, diagrams, relationships and text inside a group on notes, similar to how a human would annotate a lot of information into a logical section by combining different types of media. Therefore, this task goes beyond handwriting recognition, since converting handwriting into plain text has been studied many times, which would otherwise not fit this task because of the lack of a structured view.

This project originated from a personal need, which is making my handwritten lecture notes easier to search and compare against other lecture materials provided by my university supervisors.

### InkML Extraction (`batch_download_inkml.py`)

The `batch_download_inkml.py` script authenticates with the Microsoft Graph API to extract native OneNote handwriting data, focusing exclusively on saving `.inkml` files to capture exact pen trajectories and pressure data. It intentionally discards the associated `.html` payload due to a well documented OneNote API limitation: the HTML output cannot render handwritten strokes, instead, it fills the pages with `<!-- InkNode is not supported -->` comments.

#### Authentication & Replication Setup

To replicate this InkML extraction, you must first register an application in the [Microsoft Entra admin center](https://entra.microsoft.com). When setting up your App Registration, apply the following settings:

*   **Supported account types:** Set to *"Accounts in any organizational directory and personal Microsoft accounts"*
*   **API Permissions:** Add delegated Microsoft Graph permissions for `Notes.Read` and `User.Read`
*   **Authentication:** Under Advanced settings, set **"Allow public client flows"** to **Yes** (required for the device code login flow)

Once registered, create a `.env` file in the root of the project directory to securely store your credentials:

```env
ONENOTE_CLIENT_ID="..."
ONENOTE_TENANT="common"
```