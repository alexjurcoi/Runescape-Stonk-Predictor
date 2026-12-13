; rs3stonks.iss - the Inno Setup script that makes RS3-Stonks-Setup-<version>.exe.
; Built by build.ps1 (which passes the version); you can also open it in Inno Setup.
;
; Installs for the current user only (no admin prompt):
;   program   %LOCALAPPDATA%\Programs\RS3 Stonks     (replaced on every update)
;   user data %LOCALAPPDATA%\RS3 Stonks              (prices, picks, settings: kept)
; Running a newer Setup over an existing install updates it in place.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#define AppName   "RS3 Stonks"
#define AppExe    "RS3 Stonks.exe"
#define AppId     "AlexJurcoi.RS3Stonks.Dashboard"
#define RepoUrl   "https://github.com/alexjurcoi/Runescape-Stonk-Predictor"

[Setup]
; AppId must never change: it is how a new Setup finds the old install to update
AppId={{8D16CEC0-717B-4E12-AF15-9CD22BBC0C32}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Alex Jurcoi
AppPublisherURL={#RepoUrl}
AppSupportURL={#RepoUrl}/issues
AppUpdatesURL={#RepoUrl}/releases
DefaultDirName={localappdata}\Programs\{#AppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=RS3-Stonks-Setup-{#AppVersion}
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; close the app if it's open while updating
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "tasks.ps1"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; remove the old program files before copying the new ones (never the user's data)
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{userprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppId}"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppId}"; Tasks: desktopicon

[Run]
; the hourly and daily scheduled tasks
Filename: "powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\tasks.ps1"" -Exe ""{app}\{#AppExe}"""; \
  Flags: runhidden waituntilterminated; StatusMsg: "Setting up the hourly and daily updates..."
; a first install starts downloading prices right away, in the background
Filename: "{app}\{#AppExe}"; Parameters: "--daily"; Flags: nowait runhidden; Check: IsFirstInstall
Filename: "{app}\{#AppExe}"; Description: "Open {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\tasks.ps1"" -Remove"; \
  Flags: runhidden waituntilterminated; RunOnceId: "RemoveScheduledTasks"

[Code]
var
  UserPage: TInputQueryWizardPage;
  FirstInstall: Boolean;

function DataDir(): String;
begin
  Result := ExpandConstant('{localappdata}\{#AppName}');
end;

function SettingsFile(): String;
begin
  Result := DataDir() + '\settings.json';
end;

function IsFirstInstall(): Boolean;
begin
  Result := FirstInstall;
end;

procedure InitializeWizard();
begin
  FirstInstall := not FileExists(SettingsFile());
  UserPage := CreateInputQueryPage(wpWelcome,
    'Who is using the price data?',
    'The RuneScape Wiki asks every program that uses its prices to say who is behind it.',
    '{#AppName} gets its prices from the RuneScape Wiki''s free price service. Every ' +
    'request it makes includes a short note (a "User-Agent") saying who is using it, so ' +
    'that if something goes wrong the wiki team can contact you instead of blocking the ' +
    'program for everyone.' + #13#10#13#10 +
    'Your RuneScape name and email are only sent to the RuneScape Wiki''s price service ' +
    'in that note. They are not shared anywhere else. You can change them later in ' +
    'settings.json in ' + DataDir() + '.');
  UserPage.Add('RuneScape name:', False);
  UserPage.Add('Email (so the wiki team can reach you):', False);
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  // updating an existing install: the settings are already there
  Result := (PageID = UserPage.ID) and not FirstInstall;
end;

function Clean(S: String): String;
begin
  // keep the note valid JSON and a valid header: no quotes, backslashes, ; or ( )
  Result := Trim(S);
  StringChangeEx(Result, '\', '', True);
  StringChangeEx(Result, '"', '', True);
  StringChangeEx(Result, ';', '', True);
  StringChangeEx(Result, '(', '', True);
  StringChangeEx(Result, ')', '', True);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Email: String;
begin
  Result := True;
  if CurPageID = UserPage.ID then
  begin
    Email := Clean(UserPage.Values[1]);
    if Clean(UserPage.Values[0]) = '' then
    begin
      MsgBox('Please enter your RuneScape name.', mbError, MB_OK);
      Result := False;
    end
    else if (Pos('@', Email) < 2) or (Pos('.', Email) = 0) or (Pos(' ', Email) > 0) then
    begin
      MsgBox('Please enter a valid email address.', mbError, MB_OK);
      Result := False;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Name, Email, Agent: String;
begin
  if (CurStep = ssPostInstall) and FirstInstall then
  begin
    Name := Clean(UserPage.Values[0]);
    Email := Clean(UserPage.Values[1]);
    Agent := '{#AppName}/{#AppVersion} (RSN: ' + Name + '; contact: ' + Email + '; {#RepoUrl})';
    ForceDirectories(DataDir());
    SaveStringToFile(SettingsFile(),
      '{' + #13#10 +
      '  "rsn": "' + Name + '",' + #13#10 +
      '  "email": "' + Email + '",' + #13#10 +
      '  "user_agent": "' + Agent + '"' + #13#10 +
      '}' + #13#10, False);
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(DataDir()) then
    if MsgBox('Also delete your saved prices, picks and settings?' + #13#10 +
              '(' + DataDir() + ')', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(DataDir(), True, True, True);
end;
