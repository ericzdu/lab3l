import { useId, useRef, useState, type FormEvent } from "react";
import { Eye, EyeOff, Info } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

// The site is static (GitHub Pages) and has no account service yet, so this form
// checks its fields and then says so: it never sends or stores what is typed.
// To make sign-in real, connect an auth provider (for example Supabase Auth or
// GitHub OAuth through a small backend) in onSubmit.
export default function Login() {
  const id = useId();
  const [showPassword, setShowPassword] = useState(false);
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({});
  const [message, setMessage] = useState<string | null>(null);
  const emailRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);

  const onSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const email = String(form.get("email") ?? "").trim();
    const password = String(form.get("password") ?? "");
    const found: typeof errors = {};
    if (!email) found.email = "Enter your email address.";
    else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) found.email = "Enter an email address like name@example.com.";
    if (!password) found.password = "Enter your password.";
    setErrors(found);
    setMessage(null);
    if (found.email) emailRef.current?.focus();
    else if (found.password) passwordRef.current?.focus();
    else setMessage("Sign-in isn't available yet: lab3l doesn't have accounts set up. Nothing you typed was sent or saved.");
  };

  return (
    <section className="mx-auto flex max-w-6xl justify-center px-6 py-16">
      <Card className="w-full max-w-sm">
        <CardHeader>
          <h1 className="text-2xl font-semibold tracking-tight">Log in</h1>
          <CardDescription>For lab3l team members.</CardDescription>
        </CardHeader>
        <form noValidate onSubmit={onSubmit} aria-describedby={`${id}-notice`}>
          <CardContent className="space-y-4">
            <p id={`${id}-notice`} className="flex gap-2 rounded-md border bg-muted/50 p-3 text-xs leading-relaxed text-muted-foreground">
              <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
              Accounts are not set up yet, so signing in does not work. This page is a preview.
            </p>
            <div className="space-y-2">
              <Label htmlFor={`${id}-email`}>Email</Label>
              <Input
                ref={emailRef}
                id={`${id}-email`}
                name="email"
                type="email"
                autoComplete="email"
                aria-invalid={!!errors.email}
                aria-describedby={errors.email ? `${id}-email-error` : undefined}
              />
              {errors.email && <p id={`${id}-email-error`} className="text-xs text-destructive">{errors.email}</p>}
            </div>
            <div className="space-y-2">
              <Label htmlFor={`${id}-password`}>Password</Label>
              <div className="relative">
                <Input
                  ref={passwordRef}
                  id={`${id}-password`}
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  className="pr-10"
                  aria-invalid={!!errors.password}
                  aria-describedby={errors.password ? `${id}-password-error` : undefined}
                />
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="absolute top-0 right-0 size-9 text-muted-foreground"
                  aria-label="Show password"
                  aria-pressed={showPassword}
                  onClick={() => setShowPassword((v) => !v)}
                >
                  {showPassword ? <EyeOff aria-hidden="true" /> : <Eye aria-hidden="true" />}
                </Button>
              </div>
              {errors.password && <p id={`${id}-password-error`} className="text-xs text-destructive">{errors.password}</p>}
            </div>
            <div className="flex items-center gap-2">
              <Checkbox id={`${id}-remember`} name="remember" />
              <Label htmlFor={`${id}-remember`} className="font-normal">Keep me signed in</Label>
            </div>
            <div role="status" aria-live="polite" className="min-h-0 text-sm">
              {message && <p className="rounded-md border p-3">{message}</p>}
            </div>
          </CardContent>
          <CardFooter className="mt-6 flex-col gap-2">
            <Button type="submit" className="w-full">Log in</Button>
          </CardFooter>
        </form>
      </Card>
    </section>
  );
}
